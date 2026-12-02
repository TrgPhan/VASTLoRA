import json
import glob
import os
import numpy as np
from scipy import stats

base_dir = r"outputs/rift_core_confirmation_v3_1_5b/sst2/noniid_high_staleness"
methods = [
    "raw",
    "freshness",
    "fedrot",
    "spectral_surgery",
    "alignfed_calibration",
    "rift",
    "rift_diag",
    "rift_core",
]

results = {}

for m in methods:
    m_dir = os.path.join(base_dir, m)
    result_files = sorted(glob.glob(os.path.join(m_dir, f"{m}_seed*", "result.json")))
    results[m] = []
    for rf in result_files:
        with open(rf, "r") as f:
            d = json.load(f)
            metrics = d["metrics"]
            results[m].append({
                "seed": d["seed"],
                "acc": metrics["final_accuracy"] * 100.0,
                "nll": metrics["final_class_nll"],
                "runtime": metrics["runtime_seconds"],
                "extreme_harm": metrics.get("extreme_harmful_update_rate", 0.0),
                "late_harm": metrics.get("late_harmful_update_rate", 0.0),
                "harmful_rate": metrics.get("harmful_update_rate", 0.0),
                "peak_vram": metrics.get("peak_cuda_memory_gib", 0.0),
            })

print("=" * 80)
print(f"{'Method':<22} | {'Acc (Mean +/- Std)':<18} | {'NLL (Mean +/- Std)':<18} | {'Runtime (s)':<12} | {'Extreme Harm':<12}")
print("-" * 80)

raw_accs = [x["acc"] for x in results["raw"]]

for m in methods:
    accs = [x["acc"] for x in results[m]]
    nlls = [x["nll"] for x in results[m]]
    runtimes = [x["runtime"] for x in results[m]]
    extreme_harm = [x["extreme_harm"] for x in results[m]]
    
    acc_mean = np.mean(accs)
    acc_std = np.std(accs, ddof=1)
    nll_mean = np.mean(nlls)
    nll_std = np.std(nlls, ddof=1)
    rt_mean = np.mean(runtimes)
    harm_mean = np.mean(extreme_harm)
    
    print(f"{m:<22} | {acc_mean:6.2f}% +/- {acc_std:4.2f}% | {nll_mean:6.4f} +/- {nll_std:6.4f} | {rt_mean:8.1f}s   | {harm_mean:10.2%}")

print("=" * 80)
print("\nDETAIL PER SEED ACCURACY (%):")
seeds = [x["seed"] for x in results["raw"]]
seed_header = " | ".join([f"Seed {s}" for s in seeds])
print(f"{'Method':<22} | {seed_header} | {'Mean':<7} | {'Delta vs Raw':<12}")
print("-" * 80)

for m in methods:
    acc_by_seed = {x["seed"]: x["acc"] for x in results[m]}
    seed_str = " | ".join([f"{acc_by_seed[s]:6.2f}%" for s in seeds])
    m_mean = np.mean([acc_by_seed[s] for s in seeds])
    raw_mean = np.mean(raw_accs)
    delta = m_mean - raw_mean
    delta_str = f"{delta:+6.2f}%"
    print(f"{m:<22} | {seed_str} | {m_mean:6.2f}% | {delta_str:<12}")

print("=" * 80)
print("\nSTATISTICAL SIGNIFICANCE (Paired t-test vs Raw):")
for m in methods:
    if m == "raw":
        continue
    m_accs = [x["acc"] for x in results[m]]
    t_stat, p_val = stats.ttest_rel(m_accs, raw_accs)
    win_rate = sum(1 for m_a, r_a in zip(m_accs, raw_accs) if m_a > r_a) / len(raw_accs)
    print(f"{m:<22} vs Raw: delta = {np.mean(m_accs) - np.mean(raw_accs):+5.2f} pp | p-value = {p_val:.4f} | Seed Wins: {win_rate:.0%}")
