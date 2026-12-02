"""RAVAN async supplement on the locked Week 8 classification data protocol.

Only this method is run. Existing confirmation results are never overwritten.
FedSteer is deliberately excluded: its inactive-client replay is not implemented.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pandas as pd
import torch
import run_kaggle_3b as shared
from run_alignfed_reference import prepare_data
from run_week8_classification_matrix import _build_config
from riftlora.asyncfl import AsyncEventSimulator
from riftlora.scale.ravan import RavanAdapter, async_interpolate, async_add_delta, head_budget, update_diagnostics

METHOD = "ravan_async"
SOURCE = ROOT / "configs/rift_core_heldout_confirmation_matrix.json"
TASKS = ("sst2", "qnli", "mnli_m", "mnli_mm")
STUDY = ROOT / "configs/ravan_async_stability_study.json"
PROFILES = ("legacy", "lr_only", "conservative", "delta", "equal_speed", "iid")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def implementation_digest():
    files = sorted({*ROOT.joinpath("src").rglob("*.py"),
                    ROOT / "scripts/run_kaggle_3b.py", ROOT / "scripts/run_alignfed_reference.py",
                    ROOT / "scripts/run_week8_classification_matrix.py", Path(__file__).resolve()})
    return digest({str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in files})


def method_name(config):
    return "ravan_async_delta" if config["ravan"]["aggregation"] == "freshness_delta" else METHOD


def build_config(task_name, mode="confirmation", *, profile="legacy", learning_rate=None, accumulation=None,
                 return_multiplier=1):
    if mode not in {"confirmation", "smoke", "development"}:
        raise ValueError("unknown run mode")
    study = json.loads(STUDY.read_text(encoding="utf-8"))
    if profile not in PROFILES or profile not in study["profiles"]:
        raise ValueError("unknown RAVAN profile")
    matrix = json.loads(SOURCE.read_text(encoding="utf-8"))
    task = next((t for t in matrix["tasks"] if t["name"] == task_name), None)
    if task is None:
        raise ValueError(f"unknown task {task_name}")
    base = json.loads((ROOT / task["base_config"]).read_text(encoding="utf-8"))
    config = _build_config(base, task, matrix["regimes"][0], matrix)
    config["ravan"] = {"heads": 4, "initialization": "orthonormal_qr",
                        "head_selection": "random", "aggregation": "freshness_interpolation",
                        "budget": "per_layer_client_trainable_parameter_cap"}
    config["provenance"] = {"source_matrix_sha256": digest(matrix),
                             "phase": "historical_heldout_supplement" if mode == "confirmation" else mode,
                             "task": task_name, "profile": profile, "study_sha256": digest(study)}
    settings = study["profiles"][profile]
    exp = config["experiment"]
    lr = learning_rate if learning_rate is not None else settings.get("learning_rate", exp["local_learning_rate"])
    accum = accumulation if accumulation is not None else settings.get("accumulation", exp["gradient_accumulation_steps"])
    if not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning rate must be positive and finite")
    if isinstance(accum, bool) or not isinstance(accum, int) or accum < 1:
        raise ValueError("accumulation must be a positive integer")
    exp.update(local_learning_rate=lr, gradient_accumulation_steps=accum)
    if isinstance(return_multiplier, bool) or not isinstance(return_multiplier, int) or return_multiplier < 1:
        raise ValueError("return multiplier must be a positive integer")
    for key in ("warmup_returns", "collected_returns"):
        exp[key] *= return_multiplier
    config["ravan"]["aggregation"] = settings.get("aggregation", "freshness_interpolation")
    environment = settings.get("environment", "historical")
    if environment == "equal_speed":
        exp.update(compute_times=[1] * exp["num_clients"], regime_name="noniid_equal_speed")
    elif environment == "iid":
        exp.update(partition_mode="iid", regime_name="iid_high_staleness")
    config["provenance"]["environment"] = environment
    if mode == "development":
        ds = config["dataset"]
        if task_name == "sst2":
            # Reserve the historical train-heldout rows even during development.
            config["client_eval_reservation"] = {key: ds[key] for key in (
                "eval_split", "reserve_eval_from_train", "eval_offset", "eval_examples", "eval_shuffle_seed")}
            ds.update(eval_split="validation", reserve_eval_from_train=False, eval_offset=0)
        else:
            ds["eval_offset"] = study["development_eval_offset"]
        ds["eval_examples"] = study["development_eval_examples"]
        exp["seeds"] = study["development_seeds"]
    if mode == "smoke":
        config["experiment"].update(warmup_returns=1, collected_returns=3)
        config["dataset"]["eval_examples"] = 8
    validate_config(config)
    return config


def validate_config(config):
    shared._validate_config(config, "freshness")
    exp, spec = config["experiment"], config["ravan"]
    if config["dataset"]["task"] not in {"sst2", "qnli", "mnli"}:
        raise ValueError("classification only")
    if exp.get("buffer_size", 1) != 1 or exp.get("schedule_mode", "async") != "async":
        raise ValueError("this adaptation requires immediate async")
    if exp["local_steps"] != 1:
        raise ValueError("v3 supplement fixes one local step; multi-step selection needs a new protocol")
    if (spec.get("aggregation") not in {"freshness_interpolation", "freshness_delta"}
            or {k: v for k, v in spec.items() if k != "aggregation"} != {
                "heads": 4, "initialization": "orthonormal_qr", "head_selection": "random",
                "budget": "per_layer_client_trainable_parameter_cap"}):
        raise ValueError("unrecognized RAVAN protocol")
    if (not math.isfinite(exp["local_learning_rate"]) or exp["local_learning_rate"] <= 0
            or not isinstance(exp["gradient_accumulation_steps"], int)
            or exp["gradient_accumulation_steps"] < 1):
        raise ValueError("invalid local optimization settings")
    head_budget(exp["client_ranks"], spec["heads"])
    if exp["monitor_examples"] < 1:
        raise ValueError("independent monitor required")


def prepare_run_data(config, seed):
    if "client_eval_reservation" not in config:
        return prepare_data(config, seed)
    from datasets import load_dataset
    reserved = copy.deepcopy(config)
    reserved["dataset"].update(config["client_eval_reservation"])
    train, _, calibration, monitor, partitions = prepare_data(reserved, seed)
    ds = config["dataset"]
    if ds["eval_split"] == ds["train_split"]:
        raise ValueError("development override must use a separate evaluation split")
    raw = load_dataset(ds["hub_path"], ds.get("subset"), revision=ds.get("revision"))
    evaluation = raw[ds["eval_split"]].shuffle(seed=ds["eval_shuffle_seed"])
    start, count = ds["eval_offset"], ds["eval_examples"]
    if start < 0 or start + count > len(evaluation):
        raise ValueError("development evaluation exceeds split")
    evaluation = evaluation.select(range(start, start + count))
    shared._validate_dataset_labels(evaluation, label_column=ds["label_column"],
                                    label_count=len(shared._label_texts(ds)), split_name="development")
    return train, evaluation, calibration, monitor, partitions


def train_client(model, tokenizer, train, indices, *, rng, config):
    exp, ds = config["experiment"], config["dataset"]
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=exp["local_learning_rate"], weight_decay=exp["weight_decay"])
    optimizer.zero_grad(set_to_none=True)
    model.train()
    losses, draws = [], []
    for _ in range(exp["gradient_accumulation_steps"]):
        selected = [rng.choice(indices) for _ in range(exp["local_batch_size"])]
        draws.extend(selected)
        examples = [train[i] for i in selected]
        batch = shared._collate_examples(tokenizer, [(x, int(x[ds["label_column"]])) for x in examples],
                                          dataset_config=ds, max_length=config["model"]["max_length"])
        batch = shared._move_batch(batch, shared._model_input_device(model))
        logits, labels = shared._supervised_suffix_logits(model, batch)
        token_loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels,
                                                        ignore_index=-100, reduction="none")
        mask = labels.ne(-100)
        if tokenizer.eos_token_id is not None:
            mask &= labels.ne(tokenizer.eos_token_id)
        if not mask.any():
            raise ValueError("no supervised label tokens")
        loss = (token_loss * mask).sum() / mask.sum()
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite local loss")
        losses.append(float(loss.detach()))
        (loss / exp["gradient_accumulation_steps"]).backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, exp["gradient_clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return sum(losses) / len(losses), draws, float(norm)


def run(config, seed):
    validate_config(config)
    shared._seed_everything(seed)
    exp, ds = config["experiment"], config["dataset"]
    train, evaluation, calibration, monitor, partitions = prepare_run_data(config, seed)
    clients = shared._build_clients(exp, partitions)
    trace = AsyncEventSimulator(clients, seed=seed, buffer_size=1, schedule_mode="async").run(
        max_returns=exp["warmup_returns"] + exp["collected_returns"])
    tokenizer, model = shared._load_model(config)
    adapter = RavanAdapter(model, client_ranks=exp["client_ranks"], heads=config["ravan"]["heads"], seed=seed)
    counts = head_budget(exp["client_ranks"], config["ravan"]["heads"])
    args = dict(dataset_config=ds, max_length=config["model"]["max_length"], batch_size=exp["eval_batch_size"])
    # Head selection never consumes the legacy client-data RNG.
    data_rng, head_rng = random.Random(seed), random.Random(seed + 1000003)
    rows, snapshots = [], {0: adapter.state()}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        baseline, baseline_details = shared.evaluate_classification(model, tokenizer, evaluation, **args)
        monitor_labels = torch.tensor(list(monitor[ds["label_column"]]))
        def monitor_values():
            values = shared._per_example_classification_losses(model, tokenizer, monitor, objective="class_nll", **args)
            return float(values.mean()), {str(label): float(values[monitor_labels == label].mean())
                                          for label in sorted(set(monitor_labels.tolist()))}
        current_loss, _ = monitor_values()
        for index, event in enumerate(trace.records):
            client = int(event.client_id)
            selected = sorted(head_rng.sample(range(config["ravan"]["heads"]), counts[client]))
            adapter.load(snapshots[event.base_version], selected)
            local_loss, draws, grad_norm = train_client(model, tokenizer, train, partitions[client],
                                                         rng=data_rng, config=config)
            weight = exp["server_update_weight"] * math.exp(-exp["freshness_lambda"] * event.staleness)
            returned = adapter.state()
            base, current = snapshots[event.base_version], snapshots[event.arrival_version]
            if config["ravan"]["aggregation"] == "freshness_delta":
                state = async_add_delta(current, returned, base, selected, weight=weight)
            else:
                state = async_interpolate(current, returned, selected, weight=weight)
            diagnostics = update_diagnostics(current, returned, base, state, selected)
            diagnostics["scale_max_change"] = max(abs(float(s.detach()) - 1)
                                                   for layer in adapter.layers.values() for s in layer.scales)
            labels_drawn = [int(train[i][ds["label_column"]]) for i in draws]
            adapter.load(state)
            post_loss, per_class_monitor = monitor_values()
            if not math.isfinite(post_loss):
                raise RuntimeError("nonfinite monitor loss")
            delta = post_loss - current_loss
            snapshots[event.new_server_version] = state
            rows.append({**asdict(event), "warmup": index < exp["warmup_returns"],
                         "selected_heads": selected, "training_indices": draws, "local_loss": local_loss,
                         "training_labels": labels_drawn, "monitor_class_nll": per_class_monitor,
                         **diagnostics,
                         "gradient_norm": grad_norm, "server_weight": weight, "monitor_before": current_loss,
                         "monitor_after": post_loss, "monitor_delta": delta,
                         "harmful": delta > exp.get("harm_epsilon", 1e-6),
                         "late": event.staleness >= exp["late_tau"]})
            current_loss = post_loss
            print(f"{method_name(config)} seed={seed} return={index+1}/{len(trace.records)} monitor={post_loss:.6f}", flush=True)
        final, final_details = shared.evaluate_classification(model, tokenizer, evaluation, **args)
        measured = [r for r in rows if not r["warmup"]]
        late = [r for r in measured if r["late"]]
        metrics = {"final_accuracy": final["accuracy"], "final_class_nll": final["class_nll"],
                   "baseline_accuracy": baseline["accuracy"], "baseline_class_nll": baseline["class_nll"],
                   "harmful_update_rate": sum(r["harmful"] for r in measured) / len(measured),
                   "late_harmful_update_rate": sum(r["harmful"] for r in late) / len(late) if late else None,
                   "late_event_count": len(late), "measured_returns": len(measured),
                   "cumulative_late_harm": sum(max(0, r["monitor_delta"]) for r in late),
                   "runtime_seconds": time.perf_counter() - start,
                   "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0}
        metrics.update(client_examples_processed=sum(len(row["training_indices"]) for row in rows),
                       effective_local_batch=exp["local_batch_size"] * exp["gradient_accumulation_steps"])
        for label in range(len(shared._label_texts(ds))):
            label_rows = [row for row in final_details if row["true_label"] == label]
            metrics[f"final_class_{label}_accuracy"] = sum(row["is_correct"] for row in label_rows) / len(label_rows) if label_rows else None
            metrics[f"final_class_{label}_nll"] = sum(row["class_nll"] for row in label_rows) / len(label_rows) if label_rows else None
        return {"schema": "ravan-async-v2", "method": method_name(config), "seed": seed, "config": config,
                "config_sha256": digest(config), "implementation_sha256": implementation_digest(),
                "git_commit": shared._git_commit(), "git_dirty": shared._git_worktree_dirty(),
                "metrics": metrics, "events": rows, "baseline_eval_details": baseline_details,
                "final_eval_details": final_details, "layer_budgets": adapter.budgets,
                "data_audit": {"client_rows_sha256": digest(train.to_list()),
                               "eval_rows_sha256": digest(evaluation.to_list()),
                               "monitor_rows_sha256": digest(monitor.to_list()),
                               "reserved_gradient_rows_sha256": digest(calibration.to_list()),
                               "partitions": partitions,
                               "client_label_counts": [dict(Counter(str(train[i][ds["label_column"]]) for i in p)) for p in partitions],
                               "trace_sha256": digest([asdict(r) for r in trace.records])},
                "protocol": {"fidelity": "RAVAN building blocks; explicitly selected async adaptation",
                             "initialization": "orthonormal QR; zero H; scale reset to one per dispatch",
                             "aggregation": config["ravan"]["aggregation"],
                             "weight": "server_update_weight * exp(-freshness_lambda * staleness)",
                             "server_rank_projection": False, "rank_matched": False,
                             "server_calibration_training": False, "harm_unit": "one return after warmup",
                             "runtime_scope": "baseline evaluation, initial monitor, training, monitoring and final evaluation; excludes loading",
                             "warmup": "same RAVAN operator; no switch from a LoRA-trained warmup",
                             "phase": config["provenance"]["phase"],
                             "claim": "development or historical heldout supplement; not original-paper reproduction"}}
    finally:
        adapter.close()


def jobs_for(output, mode, tasks=None, *, profile="legacy", learning_rate=None, accumulation=None, return_multiplier=1):
    seeds = (json.loads(STUDY.read_text())["development_seeds"] if mode == "development"
             else json.loads(SOURCE.read_text())["seeds"])
    tasks = tasks or list(TASKS)
    if not set(tasks).issubset(TASKS) or len(set(tasks)) != len(tasks):
        raise ValueError("unknown or duplicate tasks")
    if mode == "smoke":
        seeds = seeds[:1]
    return [{"task": task, "seed": seed, "config": build_config(task, mode, profile=profile,
                                                              learning_rate=learning_rate, accumulation=accumulation,
                                                              return_multiplier=return_multiplier),
             "path": output / task / f"{METHOD}_seed{seed}"}
            for task in tasks for seed in seeds]


def valid_result(job, directory=None):
    directory = directory or job["path"]
    path = directory / "result.json"
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["schema"] != "ravan-async-v2" or data["method"] != method_name(job["config"]) or data["seed"] != job["seed"]
                or data["config_sha256"] != digest(job["config"])
                or digest(data["config"]) != digest(job["config"])
                or data["implementation_sha256"] != implementation_digest()):
            return False
        for name in ("events.csv", "baseline_eval_details.csv", "final_eval_details.csv"):
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != data["artifact_sha256"][name]:
                return False
        expected = job["config"]["dataset"]["eval_examples"]
        if any(len(pd.read_csv(directory / name)) != expected for name in ("baseline_eval_details.csv", "final_eval_details.csv")):
            return False
        exp = job["config"]["experiment"]
        if len(pd.read_csv(directory / "events.csv")) != exp["warmup_returns"] + exp["collected_returns"]:
            return False
        m = data["metrics"]
        events = pd.read_csv(directory / "events.csv")
        measured = events.iloc[exp["warmup_returns"]:]
        delta = measured["monitor_after"] - measured["monitor_before"]
        harm = delta > exp.get("harm_epsilon", 1e-6)
        late = measured["staleness"] >= exp["late_tau"]
        late_rate = float(harm[late].mean()) if late.any() else None
        for prefix in ("baseline", "final"):
            details = pd.read_csv(directory / f"{prefix}_eval_details.csv")
            if (not math.isclose(m[f"{prefix}_accuracy"], float(details.is_correct.mean()), abs_tol=1e-10)
                    or not math.isclose(m[f"{prefix}_class_nll"], float(details.class_nll.mean()), abs_tol=1e-10)):
                return False
        return (0 <= m["final_accuracy"] <= 1 and math.isfinite(m["final_class_nll"])
                and m["final_class_nll"] >= 0
                and math.isclose(m["harmful_update_rate"], float(harm.mean()), abs_tol=1e-12)
                and m["late_event_count"] == int(late.sum())
                and m["late_harmful_update_rate"] == late_rate
                and m["measured_returns"] == exp["collected_returns"]
                and m["client_examples_processed"] == len(events) * exp["local_batch_size"] * exp["gradient_accumulation_steps"])
    except (KeyError, TypeError, ValueError, OSError):
        return False


def write_result(result, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "result.json").exists():
        raise RuntimeError("refusing to overwrite completed result")
    hashes = {}
    for key in ("events", "baseline_eval_details", "final_eval_details"):
        path = directory / f"{key}.csv"
        pd.DataFrame(result.pop(key)).to_csv(path, index=False)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["artifact_sha256"] = hashes
    temporary = directory / "result.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(directory / "result.json")


def summarize(jobs, output):
    output.mkdir(parents=True, exist_ok=True)
    rows, missing = [], []
    for job in jobs:
        if valid_result(job):
            m = json.loads((job["path"] / "result.json").read_text())["metrics"]
            config = job["config"]
            rows.append({"task": job["task"], "seed": job["seed"], "method": method_name(config),
                         "profile": config["provenance"]["profile"], **m})
        else:
            missing.append({"task": job["task"], "seed": job["seed"]})
    (output / "completion.json").write_text(json.dumps({"expected": len(jobs), "completed": len(rows), "missing": missing}, indent=2))
    spec = jobs[0]["config"]
    report = ["# RAVAN async: stability experiment", "", f"Completed {len(rows)}/{len(jobs)} jobs.", "",
              f"Phase: {spec['provenance']['phase']}; profile: {spec['provenance']['profile']}; method: {method_name(spec)}.",
              f"LR: {spec['experiment']['local_learning_rate']}; accumulation: {spec['experiment']['gradient_accumulation_steps']}; regime: {spec['experiment']['regime_name']}.",
              "Async adaptation; parameter-budget cap, NOT equal effective rank or full paper reproduction.",
              "FedSteer excluded: inactive-client replay has not been implemented.",
              "No RIFT results overwritten or automatically merged; no GO verdict from partial results.", ""]
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(output / "runs.csv", index=False)
        for title, column in (("Accuracy", "final_accuracy"), ("Class NLL", "final_class_nll"),
                               ("Harmful", "harmful_update_rate")):
            table = frame.groupby("task")[column].agg(["count", "mean", "std"])
            if column != "final_class_nll":
                table[["mean", "std"]] *= 100
            if title == "Harmful":
                table["late_mean_pct"] = frame.groupby("task")["late_harmful_update_rate"].mean() * 100
                table["late_events_total"] = frame.groupby("task")["late_event_count"].sum()
            report.extend([f"## {title}", "", table.to_markdown(), ""])
        class_columns = [c for c in frame if c.startswith("final_class_") and c != "final_class_nll"]
        report.extend(["## Per-class diagnostics", "", frame.groupby("task")[class_columns].mean().to_markdown(), "",
                       "## Client work budget", "", frame.groupby("task")[["client_examples_processed", "effective_local_batch"]].mean().to_markdown(), ""])
    (output / "results.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Completed {len(rows)}/{len(jobs)}", flush=True)


def worker_command(job, output, mode, options):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--output-root", str(output),
               "--mode", mode, "--task", job["task"], "--worker-seed", str(job["seed"])]
    for key, value in options.items():
        if value is not None:
            command.extend(["--" + key.replace("_", "-"), str(value)])
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "development", "confirmation"), default="smoke")
    parser.add_argument("--profile", choices=PROFILES, default="legacy")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--return-multiplier", type=int, default=1)
    parser.add_argument("--task", action="append", choices=TASKS)
    parser.add_argument("--gpu", action="append", type=int)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--resume-root", action="append", type=Path, default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--worker-seed", type=int)
    args = parser.parse_args()
    output = args.output_root.resolve()
    options = dict(profile=args.profile, learning_rate=args.learning_rate, accumulation=args.accumulation,
                   return_multiplier=args.return_multiplier)
    jobs = jobs_for(output, args.mode, args.task, **options)
    if args.dry_run:
        exp = jobs[0]["config"]["experiment"]
        print(json.dumps({"method": method_name(jobs[0]["config"]), "profile": args.profile,
                          "jobs": len(jobs), "tasks": sorted({j['task'] for j in jobs}),
                          "examples_processed_per_job": (exp["warmup_returns"] + exp["collected_returns"]) * exp["local_batch_size"] * exp["gradient_accumulation_steps"],
                          "seeds": sorted({j['seed'] for j in jobs}), "example_config": jobs[0]["config"],
                          "excluded": {"fedsteer": "inactive-client replay not implemented"}}, indent=2))
        return
    if args.worker_seed is not None:
        if not args.task or len(args.task) != 1:
            raise ValueError("worker needs exactly one task")
        job = next(j for j in jobs if j["seed"] == args.worker_seed)
        if (job["path"] / "result.json").exists():
            raise RuntimeError("worker refuses existing result")
        write_result(run(job["config"], job["seed"]), job["path"])
        return
    from filelock import FileLock
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".launcher.lock"), timeout=0):
        if args.summarize_only:
            summarize(jobs, output)
            return
        gpus = args.gpu or [0]
        if len(set(gpus)) != len(gpus) or any(g < 0 or g >= torch.cuda.device_count() for g in gpus):
            raise ValueError("unique available GPU IDs required")
        if args.max_jobs is not None and args.max_jobs < 1:
            raise ValueError("max-jobs must be positive")
        pending = []
        for job in jobs:
            if (job["path"] / "result.json").exists() and not valid_result(job):
                raise RuntimeError(f"Incompatible result, use a new output root: {job['path']}")
            if not valid_result(job):
                for source in args.resume_root:
                    candidate = source / job["path"].relative_to(output)
                    if valid_result(job, candidate):
                        if job["path"].exists():
                            raise RuntimeError("partial directory blocks import; choose a separate output root")
                        shutil.copytree(candidate, job["path"])
                        break
            if valid_result(job):
                print(f"Skip {job['task']}/{job['seed']}", flush=True)
            else:
                pending.append(job)
        concurrency_limit = args.max_jobs or len(gpus)
        manifest = {"method": method_name(jobs[0]["config"]), "mode": args.mode, "options": options,
                    "implementation_sha256": implementation_digest(),
                    "jobs": [{"task": j['task'], "seed": j['seed'], "config": j['config']} for j in jobs]}
        manifest_path = output / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError("manifest changed; use a separate output root")
        manifest_path.write_text(json.dumps(manifest, indent=2))
        (output / "pip-freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
        active = {}
        try:
            last_report = time.monotonic()
            while pending or active:
                for gpu, (process, handle, job, log) in list(active.items()):
                    if process.poll() is None:
                        continue
                    handle.close()
                    del active[gpu]
                    if process.returncode or not valid_result(job):
                        print(log.read_text(encoding="utf-8", errors="replace")[-12000:], flush=True)
                        raise RuntimeError(f"Worker failed: {job['task']}/{job['seed']}; no automatic config change")
                    summarize(jobs, output)
                for gpu in gpus:
                    if gpu in active or not pending:
                        continue
                    if len(active) >= concurrency_limit:
                        break
                    job = pending.pop(0)
                    log = output / f"{job['task']}_{job['seed']}_{time.time_ns()}.log"
                    handle = log.open("w", encoding="utf-8")
                    cmd = worker_command(job, output, args.mode, options)
                    try:
                        process = subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false"))
                    except BaseException:
                        handle.close()
                        raise
                    active[gpu] = (process, handle, job, log)
                    print(f"Started {job['task']}/{job['seed']} on GPU {gpu}; log={log.name}", flush=True)
                if time.monotonic() - last_report >= 30:
                    for gpu, (_, _, job, log) in active.items():
                        with log.open("rb") as stream:
                            stream.seek(max(0, log.stat().st_size - 2048))
                            lines = stream.read().decode("utf-8", errors="replace").splitlines()
                        print(f"GPU {gpu} {job['task']}/{job['seed']}: {lines[-1] if lines else 'loading'}", flush=True)
                    last_report = time.monotonic()
                time.sleep(2)
        finally:
            for process, handle, _, _ in active.values():
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                handle.close()
            summarize(jobs, output)


if __name__ == "__main__":
    main()
