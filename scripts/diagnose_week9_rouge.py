"""Audit saved generation text without loading or changing a model."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

from rouge_score.rouge_scorer import RougeScorer
from rouge_score.tokenizers import DefaultTokenizer


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(rows):
    if not rows:
        return None
    keys = ("rouge_l", "precision", "recall", "exact_match", "limit",
            "generated_tokens", "reference_words", "prediction_words", "zero_overlap")
    return {"rows": len(rows), **{key: mean(row[key] for row in rows) for key in keys},
            "token_nll": sum(r["nll_sum"] for r in rows) / sum(r["response_tokens"] for r in rows)}


def audit(root):
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    tokenizer = DefaultTokenizer(use_stemmer=True)

    @lru_cache(maxsize=None)
    def lexical(reference, prediction):
        score = scorer.score(reference, prediction)["rougeL"]
        return score, len(tokenizer.tokenize(reference)), len(tokenizer.tokenize(prediction))

    results, cohorts, identities, baseline_texts = [], defaultdict(list), {}, set()
    checked_rows = 0
    for path in sorted(root.rglob("result.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("task") != "dolly_short_qa":
            continue
        metrics = payload["metrics"]
        ds, exp = payload["config"]["dataset"], payload["config"]["experiment"]
        identity = []
        stage_summaries = {}
        for stage in ("baseline", "final"):
            records = read_csv(path.parent / f"{stage}_eval_details.csv")
            if len(records) != ds["eval_examples"]:
                raise ValueError(f"incomplete evaluation: {path}")
            rows = []
            for row in records:
                score, ref_words, pred_words = lexical(row["reference"], row["prediction"])
                if not math.isclose(score.fmeasure, float(row["rouge_l"]), abs_tol=1e-12):
                    raise ValueError(f"ROUGE mismatch: {path}, source {row['source_id']}")
                normalize = lambda value: " ".join(value.split()).casefold()
                exact = int(normalize(row["reference"]) == normalize(row["prediction"]))
                if exact != int(row["exact_match"]):
                    raise ValueError(f"EM mismatch: {path}, source {row['source_id']}")
                if row["hit_generation_limit"] not in {"True", "False"}:
                    raise ValueError("invalid limit flag")
                rows.append({"source_id": int(row["source_id"]), "category": row["category"],
                             "rouge_l": score.fmeasure, "precision": score.precision,
                             "recall": score.recall, "exact_match": exact,
                             "reference_words": ref_words, "prediction_words": pred_words,
                             "generated_tokens": int(row["generated_tokens"]),
                             "limit": int(row["hit_generation_limit"] == "True"),
                             "zero_overlap": int(score.fmeasure == 0),
                             "nll_sum": float(row["nll_sum"]),
                             "response_tokens": int(row["response_tokens"])})
            checked_rows += len(rows)
            current_identity = [(r["source_id"], r["reference"]) for r in records]
            if identity and current_identity != identity:
                raise ValueError("baseline/final evaluation identities differ")
            identity = current_identity
            if stage == "baseline":
                baseline_texts.add(tuple(r["prediction"] for r in records))
            total = summarize(rows)
            for key, saved in (("rouge_l", "rouge_l"), ("token_nll", "nll"),
                               ("exact_match", "exact_match"), ("limit", "generation_limit_rate")):
                if not math.isclose(total[key], metrics[f"{stage}_{saved}"], abs_tol=1e-8):
                    raise ValueError(f"summary mismatch: {path}, {stage}/{key}")
            slices = {category: summarize([r for r in rows if r["category"] == category])
                      for category in sorted({r["category"] for r in rows})}
            slices.update({"limit_hit": summarize([r for r in rows if r["limit"]]),
                           "no_limit": summarize([r for r in rows if not r["limit"]]),
                           "short_reference_le_5_words": summarize([r for r in rows if r["reference_words"] <= 5])})
            stage_summaries[stage] = {"all": total, "slices": slices}
            cohorts[(payload["regime"], payload["method"], stage)].extend(rows)
        identity_key = (payload["task"], payload["regime"])
        if identity_key in identities and identities[identity_key] != identity:
            raise ValueError("different evaluation questions across paired runs")
        identities[identity_key] = identity
        selected = payload["data_diagnostics"]["generation"]["selected_source_ids"]
        role_sets = [set(value) for value in selected.values()]
        if len(set.union(*role_sets)) != sum(map(len, role_sets)):
            raise ValueError("overlap across data roles")
        events = read_csv(path.parent / "events.csv")
        expected_returns = exp["warmup_returns"] + exp["collected_returns"]
        if len(events) != expected_returns:
            raise ValueError("incomplete event trace")
        presentations = len(events) * exp["local_steps"] * exp["local_batch_size"] * exp["gradient_accumulation_steps"]
        results.append({"path": str(path), "method": payload["method"], "seed": payload["seed"],
                        "regime": payload["regime"], "stages": stage_summaries,
                        "client_sample_presentations": presentations,
                        "client_pool_size": ds["max_train_examples"],
                        "last8_monitor_loss_change": float(events[-1]["accepted_loss"]) - float(events[-8]["current_loss"]),
                        "harmful": metrics["harmful_update_rate"],
                        "late_harmful": metrics["late_harmful_update_rate"]})
    if not results:
        raise ValueError("no completed Dolly generation runs")
    aggregates = []
    for (regime, method, stage), rows in sorted(cohorts.items()):
        seeds = sorted(r["seed"] for r in results if r["regime"] == regime and r["method"] == method)
        aggregates.append({"regime": regime, "method": method, "stage": stage, "seeds": seeds,
                           "all": summarize(rows),
                           "categories": {c: summarize([r for r in rows if r["category"] == c])
                                          for c in sorted({r["category"] for r in rows})}})
    paired = []
    for regime in sorted({r["regime"] for r in results}):
        methods = sorted({r["method"] for r in results if r["regime"] == regime})
        common = set.intersection(*[{r["seed"] for r in results if r["method"] == m and r["regime"] == regime}
                                    for m in methods])
        for method in methods:
            selected = [r for r in results if r["method"] == method and r["regime"] == regime and r["seed"] in common]
            if selected:
                keys = selected[0]["stages"]["final"]["all"].keys() - {"rows"}
                paired.append({"regime": regime, "method": method, "seeds": sorted(common),
                               **{k: mean(r["stages"]["final"]["all"][k] for r in selected) for k in sorted(keys)}})
    return {"completed_runs": len(results), "checked_eval_rows": checked_rows,
            "distinct_baseline_prediction_sets": len(baseline_texts),
            "notes": ["Repeated seeds share evaluation questions; pooled row counts are not independent question counts.",
                      "Slices are retrospective diagnostics, not new confirmation endpoints.",
                      "Artifact checks do not establish factual accuracy or rule out inference/quantization issues."],
            "paired_completed_methods": paired, "aggregates": aggregates, "runs": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("completed_runs", "checked_eval_rows",
                                           "distinct_baseline_prediction_sets", "paired_completed_methods")}, indent=2))


if __name__ == "__main__":
    main()
