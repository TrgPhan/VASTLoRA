# RAVAN async held-out confirmation results

Ngay chay: 2026-09-13.

Lenh da chay:

```powershell
python scripts/run_ravan_confirmation.py --output-root outputs/week9_ravan_confirmation_heldout --mode confirmation --gpu 0
```

Trang thai: hoan thanh du `24/24` job. Khong OOM, khong crash runtime. Tong thoi gian runtime worker ghi nhan khoang `3.15` gio tren GPU local 4GB.

Artifact chinh:

- `outputs/week9_ravan_confirmation_heldout/completion.json`
- `outputs/week9_ravan_confirmation_heldout/runs.csv`
- `outputs/week9_ravan_confirmation_heldout/results.md`

## Cau hinh confirmation

- Model: `Qwen/Qwen2.5-1.5B-Instruct`, 4-bit.
- Tasks: `sst2`, `qnli`, `mnli_m`, `mnli_mm`.
- Seeds: `6101, 6102, 6103, 6104, 6105, 6106`.
- Eval: `1024` held-out examples moi task.
- FL regime: non-IID label shard + high staleness schedule.
- Returns: `8` warmup + `32` measured.
- Method: `ravan_async` only.
- Ghi chu: day la RAVAN async adaptation trong simulator hien tai, khong phai reproduction full paper RAVAN.

## Aggregate theo task

| Task | Final Acc mean | Acc std | Baseline Acc | Acc win seeds | Final NLL mean | Baseline NLL | NLL win seeds | Harmful mean | Late harmful mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | 90.49% | 2.54 | 74.12% | 6/6 | 0.2376 | 0.5363 | 6/6 | 41.15% | 57.14% |
| QNLI | 71.35% | 13.95 | 72.07% | 4/6 | 1.1311 | 0.5328 | 4/6 | 58.33% | 40.48% |
| MNLI-m | 64.34% | 7.53 | 72.56% | 2/6 | 1.0932 | 0.6828 | 0/6 | 58.85% | 40.48% |
| MNLI-mm | 63.95% | 5.90 | 71.39% | 0/6 | 1.0587 | 0.7094 | 0/6 | 58.85% | 40.48% |

## Per-seed ket qua

| Task | Seed | Final Acc | Baseline Acc | Final NLL | Baseline NLL | Harmful | Late harmful |
|---|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | 6101 | 90.33% | 74.12% | 0.2503 | 0.5363 | 46.88% | 42.86% |
| SST-2 | 6102 | 92.29% | 74.12% | 0.2217 | 0.5363 | 37.50% | 71.43% |
| SST-2 | 6103 | 92.58% | 74.12% | 0.1892 | 0.5363 | 25.00% | 57.14% |
| SST-2 | 6104 | 89.36% | 74.12% | 0.2567 | 0.5363 | 43.75% | 42.86% |
| SST-2 | 6105 | 92.38% | 74.12% | 0.1960 | 0.5363 | 34.38% | 57.14% |
| SST-2 | 6106 | 86.04% | 74.12% | 0.3116 | 0.5363 | 59.38% | 71.43% |
| QNLI | 6101 | 78.13% | 72.07% | 0.5315 | 0.5328 | 56.25% | 57.14% |
| QNLI | 6102 | 79.59% | 72.07% | 0.5183 | 0.5328 | 65.63% | 42.86% |
| QNLI | 6103 | 82.13% | 72.07% | 0.4807 | 0.5328 | 34.38% | 71.43% |
| QNLI | 6104 | 56.25% | 72.07% | 2.2806 | 0.5328 | 68.75% | 14.29% |
| QNLI | 6105 | 81.15% | 72.07% | 0.4623 | 0.5328 | 53.13% | 42.86% |
| QNLI | 6106 | 50.88% | 72.07% | 2.5129 | 0.5328 | 71.88% | 14.29% |
| MNLI-m | 6101 | 55.18% | 72.56% | 1.6788 | 0.6828 | 56.25% | 28.57% |
| MNLI-m | 6102 | 72.75% | 72.56% | 0.7667 | 0.6828 | 68.75% | 28.57% |
| MNLI-m | 6103 | 56.74% | 72.56% | 1.4943 | 0.6828 | 56.25% | 28.57% |
| MNLI-m | 6104 | 72.66% | 72.56% | 0.6924 | 0.6828 | 53.13% | 57.14% |
| MNLI-m | 6105 | 63.38% | 72.56% | 0.8980 | 0.6828 | 53.13% | 71.43% |
| MNLI-m | 6106 | 65.33% | 72.56% | 1.0292 | 0.6828 | 65.63% | 28.57% |
| MNLI-mm | 6101 | 56.93% | 71.39% | 1.5047 | 0.7094 | 56.25% | 28.57% |
| MNLI-mm | 6102 | 70.61% | 71.39% | 0.8565 | 0.7094 | 68.75% | 28.57% |
| MNLI-mm | 6103 | 57.52% | 71.39% | 1.3187 | 0.7094 | 56.25% | 28.57% |
| MNLI-mm | 6104 | 70.02% | 71.39% | 0.7557 | 0.7094 | 53.13% | 57.14% |
| MNLI-mm | 6105 | 65.33% | 71.39% | 0.8019 | 0.7094 | 53.13% | 71.43% |
| MNLI-mm | 6106 | 63.28% | 71.39% | 1.1146 | 0.7094 | 65.63% | 28.57% |

## Ket luan tam thoi

SST-2 la slice RAVAN async chay rat manh: 6/6 seed thang baseline ve ca accuracy va NLL.

QNLI la mixed: 4/6 seed thang, nhung 2 seed sup nang lam mean accuracy thap hon baseline va NLL mean tang manh. Can audit stability va protocol truoc khi goi la GO; ket qua nay chua chi ra cach sua duy nhat la gate hoac early rejection.

MNLI-m va MNLI-mm la NO-GO voi RAVAN async hien tai: accuracy mean thap hon baseline, NLL xau hon baseline, MNLI-mm khong co seed nao thang accuracy baseline.

Hoan thanh du job khong tu chung minh logic dung hay protocol da toi uu. Baseline trong bang nay la model truoc fine-tuning, khong phai RIFT/AlignFed/Spectral. Cac verdict chi ap dung cho cau hinh da chay, khong ket luan ve RAVAN paper noi chung.

Audit tiep theo: [review logic va NLL](ravan_async_logic_nll_review_vi.md). QNLI seed 6104/6106 co hai client nhanh cung chi chua nhan no, chiem 34/40 mau hoc va 95.7% tong he so tron. Can tach anh huong label-speed correlation, optimization va async adaptation truoc khi quy cho method; chua co co so noi bat buoc phai them gate moi cuu duoc RAVAN.
