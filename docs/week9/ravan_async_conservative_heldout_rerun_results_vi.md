# RAVAN async conservative held-out rerun

Run local held-out lại sau khi sửa launcher `--max-jobs` và thêm profile v2.

- Output root: `outputs/week9_ravan_confirmation_v2_conservative_heldout_rerun`
- Mode: `confirmation`
- Profile: `conservative`
- Method: `ravan_async`
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Regime: `noniid_high_staleness`
- Seeds: `6101, 6102, 6103, 6104, 6105, 6106`
- Tasks: `SST-2, QNLI, MNLI-m, MNLI-mm`
- Work budget: `40 returns x batch 1 x accumulation 4 = 160 examples/job`
- GPU: local RTX A1000 Laptop GPU 4GB, chạy tuần tự `--max-jobs 1`

## Kết quả tổng hợp

| Task | Acc mean | Acc std | Class NLL mean | Harmful | Late harmful |
|---|---:|---:|---:|---:|---:|
| SST-2 | 81.45% | 1.86 | 0.3964 | 24.48% | 66.67% |
| QNLI | 73.21% | 3.90 | 0.5267 | 55.21% | 33.33% |
| MNLI-m | 73.13% | 4.55 | 0.6349 | 50.52% | 42.86% |
| MNLI-mm | 73.31% | 3.86 | 0.6363 | 50.52% | 42.86% |

## So với RAVAN legacy held-out cũ

| Run | Task | Acc | Class NLL | Harmful | Late harmful |
|---|---|---:|---:|---:|---:|
| Conservative v2 | SST-2 | 81.45% | 0.3964 | 24.48% | 66.67% |
| Legacy cũ | SST-2 | 90.49% | 0.2376 | 41.15% | 57.14% |
| Conservative v2 | QNLI | 73.21% | 0.5267 | 55.21% | 33.33% |
| Legacy cũ | QNLI | 71.35% | 1.1311 | 58.33% | 40.48% |
| Conservative v2 | MNLI-m | 73.13% | 0.6349 | 50.52% | 42.86% |
| Legacy cũ | MNLI-m | 64.34% | 1.0932 | 58.85% | 40.48% |
| Conservative v2 | MNLI-mm | 73.31% | 0.6363 | 50.52% | 42.86% |
| Legacy cũ | MNLI-mm | 63.95% | 1.0587 | 58.85% | 40.48% |

## Nhận xét

Profile `conservative` đã giảm rủi ro NLL collapse rõ rệt trên QNLI và MNLI:

- QNLI NLL giảm từ `1.1311` xuống `0.5267`, Acc tăng nhẹ từ `71.35%` lên `73.21%`.
- MNLI-m NLL giảm từ `1.0932` xuống `0.6349`, Acc tăng từ `64.34%` lên `73.13%`.
- MNLI-mm NLL giảm từ `1.0587` xuống `0.6363`, Acc tăng từ `63.95%` lên `73.31%`.

Đổi lại, SST-2 mất lợi thế Acc khá mạnh:

- SST-2 Acc giảm từ `90.49%` xuống `81.45%`.
- SST-2 NLL tăng từ `0.2376` lên `0.3964`, dù harmful update rate giảm từ `41.15%` xuống `24.48%`.

Kết luận tạm thời: `conservative` là một profile ổn định hơn cho NLI/QNLI, nhưng chưa phải cấu hình thắng toàn diện. Nếu dùng RAVAN làm baseline/phụ lục thì nên báo cáo theo hướng trade-off: giảm NLL collapse trên task khó, nhưng không giữ được peak SST-2 của legacy.

## Kiểm tra artifact

Đã chạy audit saved-predictions:

```powershell
python scripts/audit_ravan_results.py --output-root outputs/week9_ravan_confirmation_v2_conservative_heldout_rerun --report outputs/week9_ravan_confirmation_v2_conservative_heldout_rerun/audit.json
```

Audit kiểm tra lại 24/24 result và tái tính Class NLL từ saved logits/predictions, không phát hiện mismatch số học.
