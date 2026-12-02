"""Audit saved RAVAN predictions and optionally replay data, without training."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def audit_run(path, *, verify_data=False):
    result = json.loads(path.read_text(encoding="utf-8"))
    config, seed = result["config"], result["seed"]
    exp = config["experiment"]
    for name, expected in result["artifact_sha256"].items():
        if hashlib.sha256((path.parent / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Artifact hash mismatch: {path.parent / name}")
    details = pd.read_csv(path.parent / "final_eval_details.csv")
    baseline = pd.read_csv(path.parent / "baseline_eval_details.csv")
    events = pd.read_csv(path.parent / "events.csv")
    labels = details.true_label.to_numpy(dtype=int)
    scores = -details[[f"nll_label_{i}" for i in range(len(config["dataset"]["label_texts"]))]].to_numpy()
    recalculated = np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(labels)), labels]
    max_error = float(np.abs(recalculated - details.class_nll.to_numpy()).max())
    if max_error > 1e-5 or not np.array_equal(scores.argmax(1), details.predicted_label):
        raise ValueError(f"Prediction/NLL mismatch: {path}")
    if not np.array_equal(details.is_correct, details.predicted_label.to_numpy() == labels):
        raise ValueError(f"Accuracy labels mismatch: {path}")
    metrics = result["metrics"]
    for frame, prefix in ((baseline, "baseline"), (details, "final")):
        for name, actual in (("accuracy", frame.is_correct.mean()), ("class_nll", frame.class_nll.mean())):
            if not math.isclose(metrics[f"{prefix}_{name}"], actual, abs_tol=1e-10):
                raise ValueError(f"Aggregate metric mismatch: {path}")
    exp_count = exp["warmup_returns"] + exp["collected_returns"]
    if len(events) != exp_count or len(details) != config["dataset"]["eval_examples"]:
        raise ValueError(f"Incomplete run: {path}")
    if not np.array_equal(events.arrival_version.to_numpy(), np.arange(exp_count)):
        raise ValueError(f"Unexpected version sequence: {path}")
    if not np.array_equal(events.staleness, events.arrival_version - events.base_version):
        raise ValueError(f"Incorrect staleness: {path}")
    expected_weights = exp["server_update_weight"] * np.exp(-exp["freshness_lambda"] * events.staleness)
    if not np.allclose(events.server_weight, expected_weights, atol=1e-12, rtol=0):
        raise ValueError(f"Incorrect server weights: {path}")
    if not np.allclose(events.monitor_before.iloc[1:], events.monitor_after.iloc[:-1], atol=1e-10, rtol=0):
        raise ValueError(f"Monitor chain mismatch: {path}")
    wrong = details.loc[details.is_correct == 0]
    measured = events.iloc[exp["warmup_returns"]:]
    late = measured.loc[measured.staleness >= exp["late_tau"]]
    early = measured.loc[measured.staleness < exp["late_tau"]]
    draws = [json.loads(value) for value in events.training_indices]
    summary = {
        "task": config["provenance"]["task"], "seed": seed,
        "accuracy": metrics["final_accuracy"], "class_nll": metrics["final_class_nll"],
        "nll_max_recalculation_error": max_error,
        "true_counts": details.true_label.value_counts().sort_index().to_dict(),
        "predicted_counts": details.predicted_label.value_counts().sort_index().to_dict(),
        "per_class_accuracy": details.groupby("true_label").is_correct.mean().to_dict(),
        "per_class_nll": details.groupby("true_label").class_nll.mean().to_dict(),
        "wrong_mean_confidence": float(wrong.prediction_confidence.mean()) if len(wrong) else None,
        "wrong_mean_nll": float(wrong.class_nll.mean()) if len(wrong) else None,
        "monitor_initial": float(events.monitor_before.iloc[0]),
        "monitor_min_after_return": float(events.monitor_after.min()),
        "monitor_min_return": int(events.monitor_after.idxmin()) + 1,
        "monitor_final": float(events.monitor_after.iloc[-1]),
        "returns_by_client": events.client_id.value_counts().sort_index().to_dict(),
        "weight_sum_by_client": events.groupby("client_id").server_weight.sum().to_dict(),
        "early_positive_harm": float(early.monitor_delta.clip(lower=0).sum()),
        "late_positive_harm": float(late.monitor_delta.clip(lower=0).sum()),
        "examples_drawn": sum(map(len, draws)),
        "unique_examples_drawn": len({i for row in draws for i in row}),
        "data_verified": False,
    }
    if verify_data:
        import run_ravan_confirmation as runner

        train, evaluation, calibration, monitor, partitions = runner.prepare_run_data(config, seed)
        audit = result["data_audit"]
        for field, data in (("client_rows_sha256", train), ("eval_rows_sha256", evaluation),
                            ("monitor_rows_sha256", monitor), ("reserved_gradient_rows_sha256", calibration)):
            if runner.digest(data.to_list()) != audit[field]:
                raise ValueError(f"Data hash mismatch: {field} {path}")
        if partitions != audit["partitions"]:
            raise ValueError(f"Partition mismatch: {path}")
        trace = runner.AsyncEventSimulator(runner.shared._build_clients(exp, partitions), seed=seed).run(max_returns=exp_count)
        if runner.digest([runner.asdict(event) for event in trace.records]) != audit["trace_sha256"]:
            raise ValueError(f"Trace mismatch: {path}")
        data_rng, head_rng = random.Random(seed), random.Random(seed + 1000003)
        counts = runner.head_budget(exp["client_ranks"], config["ravan"]["heads"])
        label_column = config["dataset"]["label_column"]
        train_labels = list(train[label_column])
        by_label = Counter()
        weight_by_label = Counter()
        head_labels = {str(head): Counter() for head in range(config["ravan"]["heads"])}
        for row, indices in zip(events.itertuples(), draws):
            client = int(row.client_id)
            expected_draws = [data_rng.choice(partitions[client]) for _ in range(
                exp["local_batch_size"] * exp["gradient_accumulation_steps"])]
            expected_heads = sorted(head_rng.sample(range(config["ravan"]["heads"]), counts[client]))
            if expected_draws != indices or expected_heads != json.loads(row.selected_heads):
                raise ValueError(f"Sampling mismatch: {path}, return {row.Index + 1}")
            for index in indices:
                label = str(train_labels[index])
                by_label[label] += 1
                weight_by_label[label] += row.server_weight
                for head in expected_heads:
                    head_labels[str(head)][label] += row.server_weight
        summary.update(
            data_verified=True,
            client_label_counts=[dict(Counter(str(train_labels[i]) for i in part)) for part in partitions],
            drawn_label_counts=dict(by_label),
            drawn_label_weight_sums=dict(weight_by_label),
            head_label_weight_sums={head: dict(values) for head, values in head_labels.items()},
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify-data", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.output_root.glob("*/ravan_async_seed*/result.json"))
    if not paths:
        raise ValueError("No completed RAVAN results found")
    rows = []
    for path in paths:
        row = audit_run(path, verify_data=args.verify_data)
        rows.append(row)
        print(f"Checked {row['task']}/{row['seed']}: NLL={row['class_nll']:.4f}, data={row['data_verified']}", flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "source": str(args.output_root.resolve()), "runs": rows,
        "interpretation": "Weight sums describe exposure, not actual gradient magnitude or causal attribution."
    }, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
