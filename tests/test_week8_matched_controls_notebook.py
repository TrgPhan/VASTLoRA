from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/kaggle_qwen_1_5b_week8_no_repair_server_lora.ipynb"


def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def cell(fragment: str) -> str:
    for item in notebook()["cells"]:
        source = "".join(item.get("source", []))
        if fragment in source:
            return source
    raise AssertionError(f"Cell not found: {fragment}")


def test_notebook_cells_compile() -> None:
    for index, item in enumerate(notebook()["cells"]):
        if item["cell_type"] == "code":
            compile("".join(item["source"]), f"cell-{index}", "exec")


def test_settings_default_to_complete_week8_cohort_without_training() -> None:
    scope: dict = {}
    exec(compile(cell("REPO_URL ="), "settings", "exec"), scope)
    assert scope["TASKS"] == ["sst2", "qnli", "mnli_m", "mnli_mm"]
    assert scope["VARIANTS"] == ["no_repair", "server_lora"]
    assert scope["NUM_SEEDS"] == 6 and scope["SEEDS"] is None
    assert scope["RUN_TRAINING"] is False
    assert scope["GPU_IDS"] == [0, 1]


def test_controls_have_only_the_declared_method_overrides() -> None:
    source = cell("CONTROL_SPECS =")
    assert "'method': 'rift_core'" in source
    assert "'rift_core': {'radius': 0.0}" in source
    assert "'method': 'server_lora'" in source
    assert "'steps': 3, 'learning_rate': 0.0002" in source
    assert "'collected_returns': 32" in source
    assert "'calibration_gradient_examples': 24" in source
    assert "'calibration_gate_examples': 48" in source
    assert "'monitor_examples': 48" in source


def test_execution_passes_variant_and_preserves_independent_t4_workers() -> None:
    dry_run = cell("Dry-run passed for every selected control")
    execution = cell("if RUN_TRAINING and jobs:")
    assert "'--variant', variant" in dry_run
    assert "'--variant', variant" in execution
    assert "CUDA_VISIBLE_DEVICES=str(gpu)" in execution
    assert "completed_job(job)" in execution


def test_resume_requires_current_schema_and_exact_week8_artifact_counts() -> None:
    source = cell("def completed_job")
    assert "_completed_result_matches" in source
    assert "payload.get('variant') != variant" in source
    assert "'events.csv': 40" in source
    assert "'baseline_eval_details.csv': 1024" in source
    assert "'final_eval_details.csv': 1024" in source


def test_both_controls_validate_on_every_unchanged_week8_task() -> None:
    matrix_script = ROOT / "scripts/run_week8_classification_matrix.py"
    spec = importlib.util.spec_from_file_location("matched_control_matrix", matrix_script)
    assert spec is not None and spec.loader is not None
    matrix_runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(matrix_runner)

    model_script = ROOT / "scripts/run_kaggle_3b.py"
    spec = importlib.util.spec_from_file_location("matched_control_model", model_script)
    assert spec is not None and spec.loader is not None
    model_runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_runner)

    original = json.loads(
        (ROOT / "configs/rift_core_heldout_confirmation_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    matrix = copy.deepcopy(original)
    matrix["methods"] = ["rift_core", "server_lora"]
    regime = matrix["regimes"][0]
    controls = {
        "no_repair": (
            "rift_core",
            {"rift_core": {"radius": 0.0}},
        ),
        "server_lora": (
            "server_lora",
            {"server_adaptation": {"steps": 3, "learning_rate": 0.0002}},
        ),
    }

    for task in matrix["tasks"]:
        base = json.loads((ROOT / task["base_config"]).read_text(encoding="utf-8"))
        common = matrix_runner._build_config(base, task, regime, matrix)
        for variant, (method, override) in controls.items():
            config = copy.deepcopy(common)
            for key, value in override.items():
                if isinstance(value, dict) and isinstance(config["experiment"].get(key), dict):
                    config["experiment"][key].update(value)
                else:
                    config["experiment"][key] = copy.deepcopy(value)
            model_runner._validate_config(config, method)
            assert "causal_study" not in config
            assert config["experiment"]["warmup_returns"] == 8
            assert config["experiment"]["collected_returns"] == 32
            assert config["experiment"]["calibration_gradient_examples"] == 24
            assert config["experiment"]["calibration_gate_examples"] == 48
            assert config["experiment"]["monitor_examples"] == 48
            assert config["dataset"]["eval_examples"] == 1024
            if variant == "no_repair":
                assert config["experiment"]["rift_core"]["radius"] == 0.0
