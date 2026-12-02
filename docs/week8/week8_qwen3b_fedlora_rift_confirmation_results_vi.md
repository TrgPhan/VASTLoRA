# Qwen 2.5 3B FedLoRA/RIFT confirmation

## Pham vi va tinh toan ven

- Model: `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`.
- Regime: `noniid_high_staleness`; 8 warm-up returns, 32 measured returns va 1,024 mau evaluation moi run.
- Git commit: `3a528c95ff0f7d721fee634a2ce6b96ad5521c15`; worktree sach; schema `5`.
- Cohort da du `4 task x 8 method x 3 seed = 96` `result.json` chinh thuc.
- Moi cap task-method deu co cac seed `6101`, `6102`, `6103`; khong co khoa trung hoac artifact thieu.
- So lieu la mean +/- sample SD tren ba seed. Accuracy va harmful rate dung don vi diem phan tram.

## Accuracy (%)

| Task | Raw | FedRot | FLoRA | FedAvg | FlexLoRA | RIFT | RIFT-Core | RIFT-Diag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | **92.35 +/- 0.88** | 90.92 +/- 0.99 | **92.35 +/- 0.84** | 89.84 +/- 0.20 | 91.11 +/- 1.15 | 91.76 +/- 1.77 | 91.86 +/- 1.98 | 91.70 +/- 1.92 |
| QNLI | 77.70 +/- 5.02 | 82.10 +/- 0.15 | 77.73 +/- 4.98 | **82.39 +/- 0.11** | 81.51 +/- 0.76 | 82.19 +/- 0.57 | 81.28 +/- 1.33 | 80.27 +/- 1.07 |
| MNLI-m | 82.06 +/- 3.44 | 76.79 +/- 7.97 | 82.06 +/- 3.36 | 77.18 +/- 6.40 | 76.86 +/- 7.82 | **84.18 +/- 1.61** | 83.69 +/- 1.01 | 83.69 +/- 0.87 |
| MNLI-mm | 82.65 +/- 1.00 | 79.00 +/- 3.75 | 82.78 +/- 1.10 | 79.39 +/- 2.88 | 79.10 +/- 3.86 | **82.81 +/- 0.74** | 82.42 +/- 0.10 | 82.45 +/- 0.28 |

## Class NLL (thap hon tot hon)

| Task | Raw | FedRot | FLoRA | FedAvg | FlexLoRA | RIFT | RIFT-Core | RIFT-Diag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | 0.218943 +/- 0.021540 | 0.209235 +/- 0.016784 | 0.219218 +/- 0.020931 | 0.227447 +/- 0.009229 | 0.204539 +/- 0.017534 | 0.201566 +/- 0.026335 | 0.213072 +/- 0.024412 | **0.197832 +/- 0.028883** |
| QNLI | 0.878600 +/- 0.386613 | 0.649533 +/- 0.017233 | 0.881971 +/- 0.387530 | 0.624734 +/- 0.009391 | 0.677094 +/- 0.056800 | 0.562681 +/- 0.030718 | **0.524436 +/- 0.035217** | 0.561138 +/- 0.016260 |
| MNLI-m | 1.171620 +/- 0.131232 | 1.138290 +/- 0.334400 | 1.176400 +/- 0.131313 | 1.032258 +/- 0.250489 | 1.165278 +/- 0.343588 | 0.718257 +/- 0.062802 | **0.634564 +/- 0.053599** | 0.646075 +/- 0.009930 |
| MNLI-mm | 1.088197 +/- 0.016373 | 1.021605 +/- 0.213946 | 1.092895 +/- 0.014557 | 0.930926 +/- 0.165064 | 1.046030 +/- 0.214149 | 0.714293 +/- 0.024339 | **0.627124 +/- 0.038587** | 0.633834 +/- 0.003341 |

## Harmful / late harmful (%)

Moi o co dang `harmful / late harmful`; ca hai deu cang thap cang tot.

| Task | Raw | FedRot | FLoRA | FedAvg | FlexLoRA | RIFT | RIFT-Core | RIFT-Diag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | 38.54 +/- 18.04 / 52.38 +/- 21.82 | 39.58 +/- 14.77 / 66.67 +/- 8.25 | 34.38 +/- 21.65 / 42.86 +/- 28.57 | 37.50 +/- 13.62 / 66.67 +/- 8.25 | 40.63 +/- 14.32 / 66.67 +/- 8.25 | 22.92 +/- 7.22 / 33.33 +/- 16.50 | **15.63 +/- 5.41 / 28.57 +/- 14.29** | **15.63 +/- 10.83 / 28.57 +/- 24.74** |
| QNLI | 55.21 +/- 18.04 / 61.90 +/- 29.74 | 51.04 +/- 17.77 / 42.86 +/- 0.00 | 59.38 +/- 13.62 / 66.67 +/- 29.74 | 56.25 +/- 8.27 / 42.86 +/- 14.29 | 55.21 +/- 12.63 / 28.57 +/- 0.00 | 30.21 +/- 15.42 / 4.76 +/- 8.25 | 1.04 +/- 1.80 / **0.00 +/- 0.00** | **0.00 +/- 0.00 / 0.00 +/- 0.00** |
| MNLI-m | 65.63 +/- 10.83 / 47.62 +/- 21.82 | 55.21 +/- 7.86 / 47.62 +/- 8.25 | 64.58 +/- 11.83 / 47.62 +/- 21.82 | 58.33 +/- 4.77 / 47.62 +/- 16.50 | 56.25 +/- 6.25 / 42.86 +/- 14.29 | 36.46 +/- 3.61 / 23.81 +/- 21.82 | **6.25 +/- 8.27 / 14.29 +/- 24.74** | **6.25 +/- 10.83** / 19.05 +/- 32.99 |
| MNLI-mm | 65.63 +/- 10.83 / 47.62 +/- 21.82 | 55.21 +/- 7.86 / 47.62 +/- 8.25 | 64.58 +/- 11.83 / 47.62 +/- 21.82 | 58.33 +/- 4.77 / 47.62 +/- 16.50 | 56.25 +/- 6.25 / 42.86 +/- 14.29 | 36.46 +/- 3.61 / 23.81 +/- 21.82 | **6.25 +/- 8.27 / 14.29 +/- 24.74** | **6.25 +/- 10.83** / 19.05 +/- 32.99 |

## Chi phi va trade-off

- Nam baseline khong gate chap nhan 100% measured updates, peak VRAM khoang `3.07 GiB`, va ton khoang 5.7-11.0 phut/run tuy task.
- RIFT chap nhan `85.42-95.83%`, ton khoang 12.5-19.9 phut/run.
- RIFT-Core chap nhan `22.92-56.25%`, ton khoang 35.8-53.0 phut/run.
- RIFT-Diag chap nhan `36.46-68.75%`, ton khoang 36.0-53.0 phut/run.
- RIFT family dung peak VRAM khoang `3.25-4.71 GiB`, cao hon baseline do calibration scoring va repair/gating.

## Verdict

- SST-2: Raw/FLoRA giu Accuracy cao nhat; RIFT-Diag co NLL tot nhat, con RIFT-Core/RIFT-Diag giam harmful rate.
- QNLI: FedAvg-LoRA co Accuracy cao nhat, hon RIFT `0.20 pp`; RIFT-Core co NLL tot nhat va RIFT-Diag dat harmful/late harmful bang 0 trong cohort nay.
- MNLI-m: RIFT co Accuracy cao nhat; RIFT-Core co NLL va late harmful tot nhat.
- MNLI-mm: RIFT co mean Accuracy cao nhat, nhung chi hon FLoRA `0.03 pp`, khong nen dien giai nhu mot chenh lech co y nghia; RIFT-Core thang ro hon ve NLL va harmful metrics.

Cohort 3B ung ho claim rang RIFT family cai thien calibration va kha nang chong harmful async update trong non-IID + high-staleness. No khong chung minh RIFT thang Accuracy tren moi task. Ba seed chi la bang chung confirmation ban dau; paper van can paired uncertainty/significance va mot cohort seed rong hon neu dua ra claim thong ke manh.
