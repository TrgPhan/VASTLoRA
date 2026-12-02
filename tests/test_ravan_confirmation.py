"""Algebra, protocol and offline real-Qwen tests for the RAVAN supplement."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from riftlora.scale.ravan import RavanHeads, RavanAdapter, aggregate_products, async_interpolate, async_add_delta, update_diagnostics, budget_rank, head_budget
from riftlora.scale.peft_bridge import named_peft_lora_modules

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ravan_runner", ROOT / "scripts/run_ravan_confirmation.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_qr_bases_zero_initialization_dense_equivalence_and_rng():
    torch.manual_seed(42)
    rng = torch.get_rng_state().clone()
    layer = RavanHeads(16, 12, heads=4, rank=3, seed=22)
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(layer.left.T @ layer.left, torch.eye(12), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(layer.right.T @ layer.right, torch.eye(12), atol=1e-6, rtol=1e-5)
    x = torch.randn(2, 5, 16)
    assert torch.count_nonzero(layer(x)) == 0
    state = torch.randn(4, 3, 3)
    layer.load(state, [0, 2])
    with torch.no_grad():
        layer.scales[0].fill_(2)
    dense = sum(layer.left[:, i*3:(i+1)*3] @ layer.state()[i] @ layer.right[:, i*3:(i+1)*3].T for i in range(4))
    torch.testing.assert_close(layer(x), x @ dense.T, atol=2e-6, rtol=1e-5)
    layer(x).square().mean().backward()
    assert layer.cores[0].grad is not None and layer.scales[0].grad is not None
    assert layer.cores[1].grad is None and layer.scales[1].grad is None
    assert layer.left.grad is None
    product = layer.state()
    layer.load(product)
    assert all(s.item() == 1 for s in layer.scales)
    torch.testing.assert_close(layer.state(), product)


def test_equation8_and_async_interpolation():
    current = torch.ones(4, 2, 2)
    a, b = current * 2, current * 6
    result = aggregate_products([a, b], [[0, 1], [1, 2]], current)
    torch.testing.assert_close(result[:, 0, 0], torch.tensor([2., 4., 6., 1.]))
    actual = async_interpolate({"x": current}, {"x": a}, [0], weight=.25)["x"]
    torch.testing.assert_close(actual[:, 0, 0], torch.tensor([1.25, 1., 1., 1.]))
    torch.testing.assert_close(current, torch.ones_like(current))
    # No stale head replacement when no client trained that head.
    untouched = async_interpolate({"x": current}, {"x": b}, [], weight=1)["x"]
    torch.testing.assert_close(untouched, current)


@pytest.mark.parametrize("inputs,outputs", [(1536, 1536), (1536, 256), (16, 8)])
def test_budget_maps_rank_heterogeneity_without_increasing_parameter_cap(inputs, outputs):
    ranks = [2, 4, 8, 4]
    counts = head_budget(ranks, 4)
    assert counts == [1, 2, 4, 2]
    rank = budget_rank(inputs, outputs, heads=4, lora_rank=2, active_heads=1)
    assert 4 * rank <= min(inputs, outputs)
    for k, r in zip(counts, ranks):
        assert k * (rank * rank + 1) <= r * (inputs + outputs)


@pytest.mark.parametrize("weight", [-1, 2, float("nan")])
def test_invalid_async_weights(weight):
    with pytest.raises(ValueError):
        async_interpolate({}, {}, [], weight=weight)


def test_manifest_preserves_old_tasks_seeds_and_environment(tmp_path):
    matrix = json.loads(runner.SOURCE.read_text())
    jobs = runner.jobs_for(tmp_path, "confirmation")
    assert len(jobs) == 24
    assert {j["seed"] for j in jobs} == set(range(6101, 6107))
    for task in matrix["tasks"]:
        base = json.loads((ROOT / task["base_config"]).read_text())
        expected = runner._build_config(base, task, matrix["regimes"][0], matrix)
        actual = runner.build_config(task["name"])
        for key in ("model", "dataset", "experiment"):
            assert actual[key] == expected[key]
    assert len(runner.jobs_for(tmp_path, "smoke")) == 4
    assert all(j["config"]["dataset"]["eval_examples"] == 8 for j in runner.jobs_for(tmp_path, "smoke"))
    with pytest.raises(ValueError):
        runner.jobs_for(tmp_path, "confirmation", ["typo"])


class TinyTokenizer:
    eos_token = "<eos>"
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text, *, add_special_tokens):
        if add_special_tokens:
            return {"input_ids": [1, 3, 4]}
        words = {"negative": 5, "positive": 6, "yes": 5, "no": 6,
                 "true": 5, "unknown": 6, "false": 7}
        ids = [] if text == "<eos>" else [next((v for k, v in words.items() if k in text), 7)]
        if "<eos>" in text:
            ids.append(2)
        return {"input_ids": ids}


def tiny_model():
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    config = Qwen2Config(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
                         use_cache=False, attention_dropout=0.)
    return get_peft_model(Qwen2ForCausalLM(config), LoraConfig(
        r=8, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0,
        task_type=TaskType.CAUSAL_LM))


@pytest.mark.parametrize("task", runner.TASKS)
def test_real_tiny_qwen_all_tasks_complete_and_resume_validation(monkeypatch, tmp_path, task):
    from datasets import Dataset
    model = tiny_model()
    config = runner.build_config(task, "smoke")
    config["model"].update(max_length=12, load_in_4bit=False)
    config["dataset"].update(max_train_examples=12, eval_examples=6)
    config["experiment"].update(calibration_gradient_examples=3, calibration_gate_examples=3,
                                 monitor_examples=3, eval_batch_size=2)
    if task == "sst2":
        config["experiment"].update(warmup_returns=8, collected_returns=32)
    labels = 3 if task.startswith("mnli") else 2
    data = Dataset.from_list([{"sentence": f"text {i}", "question": f"question {i}",
                              "premise": f"premise {i}", "hypothesis": f"hypothesis {i}",
                              "label": i % labels} for i in range(24)])
    monkeypatch.setattr(runner, "prepare_data", lambda c, s: (data.select(range(12)), data.select(range(12, 18)),
                                                              data.select(range(18, 21)), data.select(range(21, 24)),
                                                              [list(range(i, 12, 4)) for i in range(4)]))
    monkeypatch.setattr(runner.shared, "_load_model", lambda c: (TinyTokenizer(), model))
    frozen_before = {n: p.detach().clone() for n, p in model.named_parameters()}
    result = runner.run(config, seed=6101)
    assert len(result["events"]) == (40 if task == "sst2" else 4)
    assert result["metrics"]["measured_returns"] == (32 if task == "sst2" else 3)
    if task == "sst2":
        late = [e for e in result["events"][8:] if e["staleness"] >= 4]
        assert len(late) == 7
        assert result["metrics"]["late_event_count"] == len(late)
        assert result["metrics"]["late_harmful_update_rate"] == sum(e["harmful"] for e in late) / len(late)
    else:
        assert result["metrics"]["late_event_count"] == 0
        assert result["metrics"]["late_harmful_update_rate"] is None
    import random
    expected_rng = random.Random(6101)
    for event in result["events"]:
        indices = list(range(int(event["client_id"]), 12, 4))
        assert event["training_indices"] == [expected_rng.choice(indices)]
    assert len(result["final_eval_details"]) == 6
    assert result["protocol"]["server_calibration_training"] is False
    assert any(torch.count_nonzero(p) for n, p in model.named_parameters() if "ravan_heads.cores" in n)
    for name, parameter in model.named_parameters():
        if name in frozen_before:
            torch.testing.assert_close(parameter, frozen_before[name], atol=0, rtol=0)
    assert all(not m._forward_hooks for m in named_peft_lora_modules(model).values())
    path = tmp_path / task
    job = {"path": path, "config": config, "seed": 6101, "task": task}
    runner.write_result(result, path)
    assert runner.valid_result(job)
    runner.summarize([job], tmp_path / "summary")
    assert "Completed 1/1" in (tmp_path / "summary/results.md").read_text()
    with pytest.raises(RuntimeError, match="overwrite"):
        runner.write_result({}, path)
    (path / "events.csv").write_text("tampered")
    assert not runner.valid_result(job)


def test_nonzero_lora_branch_rejected():
    model = tiny_model()
    for name, p in model.named_parameters():
        if "lora_B" in name:
            with torch.no_grad():
                p.fill_(1)
    with pytest.raises(ValueError, match="zero standard"):
        RavanAdapter(model, client_ranks=[2, 4, 8, 4], heads=4, seed=1)


def test_delta_does_not_rollback_a_stale_client_with_zero_progress():
    current = {"x": torch.full((4, 2, 2), 10.)}
    base = {"x": torch.full((4, 2, 2), 2.)}
    untouched = async_add_delta(current, base, base, [0], weight=.25)
    torch.testing.assert_close(untouched["x"], current["x"], atol=0, rtol=0)
    returned = {"x": base["x"] + 4}
    actual = async_add_delta(current, returned, base, [0], weight=.25)
    torch.testing.assert_close(actual["x"][:, 0, 0], torch.tensor([11., 10., 10., 10.]))
    diagnostics = update_diagnostics(current, returned, base, actual, [0])
    assert diagnostics["local_delta_norm"] == 8
    assert diagnostics["stale_drift_norm"] == 16
    assert diagnostics["server_step_norm"] == 2
    assert not torch.equal(async_interpolate(current, returned, [0], weight=.25)["x"], actual["x"])
    for invalid in (-1, float("nan"), 2):
        with pytest.raises(ValueError):
            async_add_delta(current, returned, base, [0], weight=invalid)
    with pytest.raises(ValueError):
        async_add_delta(current, returned, {}, [0], weight=.5)
    with pytest.raises(ValueError):
        async_add_delta(current, returned, base, [0, 0], weight=.5)


def test_profiles_keep_data_fixed_and_isolate_each_ablation(tmp_path):
    configs = {p: runner.build_config("qnli", profile=p) for p in runner.PROFILES}
    for config in configs.values():
        assert config["dataset"] == configs["legacy"]["dataset"]
    assert configs["legacy"]["experiment"]["local_learning_rate"] == 2e-4
    assert configs["lr_only"]["experiment"]["local_learning_rate"] == 5e-5
    assert configs["lr_only"]["experiment"]["gradient_accumulation_steps"] == 1
    assert configs["conservative"]["experiment"]["gradient_accumulation_steps"] == 4
    assert configs["delta"]["experiment"] == configs["conservative"]["experiment"]
    assert runner.method_name(configs["delta"]) == "ravan_async_delta"
    assert configs["equal_speed"]["experiment"]["compute_times"] == [1] * 4
    assert configs["iid"]["experiment"]["partition_mode"] == "iid"
    equal_examples = runner.build_config("qnli", profile="lr_only", return_multiplier=4)
    assert equal_examples["experiment"]["warmup_returns"] == 32
    assert equal_examples["experiment"]["collected_returns"] == 128
    for mode, count in (("smoke", 4), ("development", 12), ("confirmation", 24)):
        assert len(runner.jobs_for(tmp_path, mode, profile="delta")) == count
    for kwargs in ({"learning_rate": float("nan")}, {"learning_rate": 0},
                   {"accumulation": 0}, {"accumulation": 1.5}, {"return_multiplier": 0}):
        with pytest.raises(ValueError):
            runner.build_config("qnli", **kwargs)


def test_development_eval_reserves_historical_sst2_holdout(monkeypatch):
    from datasets import Dataset
    import datasets
    config = runner.build_config("sst2", "development", profile="conservative")
    assert config["dataset"]["eval_split"] == "validation"
    assert config["client_eval_reservation"]["eval_offset"] == 4096
    assert config["client_eval_reservation"]["eval_examples"] == 1024
    seen = []
    def prepared(c, seed):
        seen.append(c)
        return "clients", None, "calibration", "monitor", [[1]]
    monkeypatch.setattr(runner, "prepare_data", prepared)
    validation = Dataset.from_list([{"sentence": str(i), "label": i % 2} for i in range(600)])
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: {"validation": validation})
    train, evaluation, calibration, monitor, partitions = runner.prepare_run_data(config, 4101)
    assert train == "clients" and calibration == "calibration" and monitor == "monitor"
    assert partitions == [[1]] and len(evaluation) == 512
    assert seen[0]["dataset"]["eval_split"] == "train"
    assert seen[0]["dataset"]["reserve_eval_from_train"] is True
    assert config["dataset"]["eval_split"] == "validation"
    for task in ("qnli", "mnli_m", "mnli_mm"):
        dev = runner.build_config(task, "development")["dataset"]
        heldout = runner.build_config(task)["dataset"]
        assert dev["eval_offset"] + dev["eval_examples"] <= heldout["eval_offset"]
        assert dev["eval_shuffle_seed"] == heldout["eval_shuffle_seed"]


def test_worker_receives_all_profile_overrides(tmp_path):
    options = dict(profile="delta", learning_rate=2e-5, accumulation=8, return_multiplier=2)
    job = runner.jobs_for(tmp_path, "development", ["qnli"], **options)[0]
    command = runner.worker_command(job, tmp_path, "development", options)
    assert all(isinstance(arg, str) for arg in command)
    assert command[command.index("--profile") + 1] == "delta"
    assert command[command.index("--accumulation") + 1] == "8"
    assert command[command.index("--learning-rate") + 1] == "2e-05"
    assert command[command.index("--return-multiplier") + 1] == "2"
    assert job["config"]["experiment"]["gradient_accumulation_steps"] == 8


@pytest.mark.parametrize("profile", ["conservative", "delta", "equal_speed", "iid"])
def test_new_profiles_complete_tiny_model_and_log_actual_work(monkeypatch, tmp_path, profile):
    from datasets import Dataset
    config = runner.build_config("qnli", "smoke", profile=profile)
    config["model"].update(max_length=12, load_in_4bit=False)
    config["dataset"].update(max_train_examples=12, eval_examples=6)
    config["experiment"].update(calibration_gradient_examples=3, calibration_gate_examples=3,
                                 monitor_examples=3, eval_batch_size=2)
    data = Dataset.from_list([{"sentence": str(i), "question": "q", "label": i % 2} for i in range(24)])
    monkeypatch.setattr(runner, "prepare_data", lambda c, s: (data.select(range(12)), data.select(range(12, 18)),
                           data.select(range(18, 21)), data.select(range(21, 24)),
                           [list(range(i, 12, 4)) for i in range(4)]))
    monkeypatch.setattr(runner.shared, "_load_model", lambda c: (TinyTokenizer(), tiny_model()))
    result = runner.run(config, seed=6101)
    assert result["metrics"]["client_examples_processed"] == 16
    assert result["metrics"]["effective_local_batch"] == 4
    assert result["method"] == ("ravan_async_delta" if profile == "delta" else "ravan_async")
    for event in result["events"]:
        assert len(event["training_labels"]) == len(event["training_indices"]) == 4
        assert set(event["monitor_class_nll"]) == {"0", "1"}
        assert event["local_delta_norm"] >= 0
        assert event["server_step_norm"] >= 0
        assert event["scale_max_change"] >= 0
    if profile == "equal_speed":
        assert result["metrics"]["late_event_count"] == 0
        assert result["metrics"]["late_harmful_update_rate"] is None
    path = tmp_path / profile
    runner.write_result(result, path)
    assert runner.valid_result({"path": path, "config": config, "seed": 6101})
    modified_config = runner.build_config("qnli", "smoke", profile=profile, accumulation=8)
    assert not runner.valid_result({"path": path, "config": modified_config, "seed": 6101})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NF4 integration requires CUDA")
def test_nf4_gradient_checkpointing_trains_only_ravan_heads(tmp_path, monkeypatch):
    import random
    from datasets import Dataset
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    small = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        use_cache=False, attention_dropout=0.))
    small.save_pretrained(tmp_path / "tiny")
    del small
    config = runner.build_config("sst2", "smoke")
    config["model"].update(name=str(tmp_path / "tiny"), revision=None, max_length=12, load_in_4bit=True)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: TinyTokenizer())
    tokenizer, model = runner.shared._load_model(config)
    assert model.is_loaded_in_4bit and model.is_gradient_checkpointing
    # bitsandbytes lazily casts linear biases on first forward, as in baseline eval.
    model.eval()
    with torch.no_grad():
        model(input_ids=torch.tensor([[1, 3, 4]], device="cuda"),
              attention_mask=torch.ones(1, 3, dtype=torch.long, device="cuda"))
    frozen = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    adapter = RavanAdapter(model, client_ranks=[2, 4, 8, 4], heads=4, seed=3)
    try:
        adapter.load(adapter.state(), [0, 2])
        data = Dataset.from_list([{"sentence": "good", "label": 1}, {"sentence": "bad", "label": 0}])
        loss, draws, norm = runner.train_client(model, tokenizer, data, [0, 1], rng=random.Random(1), config=config)
        assert 0 < norm and loss > 0 and draws == [0]
        assert any(torch.count_nonzero(v) for v in adapter.state().values())
        for name, p in model.named_parameters():
            if name in frozen:
                torch.testing.assert_close(p.detach().cpu(), frozen[name], atol=0, rtol=0)
        for layer in adapter.layers.values():
            assert not torch.count_nonzero(layer.state()[1])
            assert not torch.count_nonzero(layer.state()[3])
    finally:
        adapter.close()
