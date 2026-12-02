# Week 9 Qwen 7B: kết quả hiện tại

Cập nhật: 2026-09-22 11:13 +07. Đây là snapshot riêng cho cohort Qwen 7B,
không trộn với các bảng Qwen 1.5B trong các báo cáo Week 9 cũ.

## Protocol và trạng thái

- Model: `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`, NF4.
- Regime: `noniid_high_staleness`, seed `9101`, Dolly short QA, 8 warmup + 512 measured returns.
- Mốc learning curve: measured returns `64, 128, 256, 512`.
- Release đang chạy: `rift-week9-7b-e152815eb13d` (commit `e152815eb13d8ad7ffa4f4948e9c2bc1e5191e00`).
- Trạng thái lúc snapshot: seed `9102` đã có 4/6 `result.json` cuối (`raw`, `spectral_surgery`, `alignfed_calibration`, `rift`); `rift_diag` và `rift_core` vẫn đang chạy.

## Kết quả đã lưu

Các giá trị cuối của `raw` và `spectral_surgery` là artifact 7B đã có trên máy,
ở release cũ commit `fed42ae987b8d1b5fea550d935ea6908316f6222`. `rift` là
result cuối của release hiện tại. `rift_diag` mới có checkpoint 128/512, chưa
phải result cuối.

| Method | Seed | Returns | Token NLL ↓ | Perplexity ↓ | ROUGE-L ↑ | Exact match | Harmful update | Acceptance | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` | 9101 | 512 | 1.444991 | 4.241814 | 0.336372 | 4.6875% | 42.1875% | 100.00% | 27.8 phút |
| `spectral_surgery` | 9101 | 512 | 1.447395 | 4.252025 | 0.349097 | 6.25% | 42.9688% | 100.00% | 56.7 phút |
| `rift` | 9101 | 512 | 1.455784 | 4.287844 | **0.350031** | 4.6875% | **31.25%** | 91.02% | 133.0 phút |
| `rift_diag` | 9101 | 512 | 1.488657 | 4.431141 | 0.331537 | 3.9063% | 7.2266% | 35.74% | 352.6 phút |

`rift_diag` final có late-harmful rate `6.1404%` trên `114` late events.
Acceptance cuối chỉ còn `35.74%`; đây là tín hiệu safety/coverage cần báo cáo,
không nên gọi là chiến thắng chỉ vì NLL giảm.

## Tổng hợp hai seed (9101 và 9102)

Bảng dưới dùng các `result.json` cuối của cả hai seed, không dùng checkpoint.
Giá trị là `mean ± SD` trên `n=2`; các cột phần trăm dùng đơn vị điểm phần trăm
(`pp`). Runtime tính theo phút. `raw` và `spectral_surgery` seed `9101` là
artifact convergence của release cũ, nên đây là tổng hợp mô tả để xem độ ổn định,
không phải một kiểm định thống kê độc lập.

| Method | Token NLL ↓ | Perplexity ↓ | ROUGE-L ↑ | Exact match | Harmful update | Acceptance | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw` | 1.443482 ± 0.002134 | 4.235423 ± 0.009039 | 0.347247 ± 0.015379 | 4.30% ± 0.55 pp | 40.72% ± 2.07 pp | 100.00% ± 0.00 pp | 37.8 ± 14.2 phút |
| `spectral_surgery` | 1.442459 ± 0.006981 | 4.231139 ± 0.029537 | 0.352167 ± 0.004342 | 5.86% ± 0.55 pp | 41.41% ± 2.21 pp | 100.00% ± 0.00 pp | 80.0 ± 33.0 phút |
| `alignfed_calibration` | 1.473252 ± 0.010516 | 4.363523 ± 0.045885 | 0.325870 ± 0.014239 | 4.30% ± 0.55 pp | 15.04% ± 4.70 pp | 54.59% ± 2.62 pp | 211.9 ± 4.1 phút |
| `rift` | 1.454118 ± 0.002356 | 4.280713 ± 0.010084 | 0.342952 ± 0.010010 | 3.91% ± 1.10 pp | 29.79% ± 2.07 pp | 92.09% ± 1.52 pp | 139.4 ± 9.1 phút |
| `rift_diag` | 1.484514 ± 0.005859 | 4.412859 ± 0.025854 | 0.332200 ± 0.000936 | 4.30% ± 0.55 pp | 5.27% ± 2.76 pp | 36.04% ± 0.41 pp | 380.6 ± 39.7 phút |
| `rift_core` | 1.483878 ± 0.010879 | 4.410143 ± 0.047978 | 0.334809 ± 0.002221 | 4.30% ± 0.55 pp | 4.30% ± 0.28 pp | 27.15% ± 1.38 pp | 388.8 ± 25.5 phút |

## File artifact cục bộ

- [`raw_seed9101_result.json`](<C:/Users/Ad/Downloads/VASTLoRA/outputs/week9_7b_current_results/raw_seed9101_result.json>)
- [`spectral_surgery_seed9101_result.json`](<C:/Users/Ad/Downloads/VASTLoRA/outputs/week9_7b_current_results/spectral_surgery_seed9101_result.json>)
- [`rift_seed9101_result.json`](<C:/Users/Ad/Downloads/VASTLoRA/outputs/week9_7b_current_results/rift_seed9101_result.json>)
- [`rift_diag_seed9101_returns_0128_metrics.json`](<C:/Users/Ad/Downloads/VASTLoRA/outputs/week9_7b_current_results/rift_diag_seed9101_returns_0128_metrics.json>)
- [`rift_diag_seed9101_returns_0256_metrics.json`](<C:/Users/Ad/Downloads/VASTLoRA/outputs/week9_7b_current_results/rift_diag_seed9101_returns_0256_metrics.json>)

## Chưa có trong snapshot này

Các kết quả seed `9102` được cập nhật liên tục trong bảng watcher bên dưới.
Hiện `alignfed_calibration` và `rift` đã có result cuối; `rift_diag` và
`rift_core` đang ở checkpoint 256/512. Các số của tài liệu Week 9 cũ là Qwen
1.5B và không được nhập vào bảng 7B này.

ROUGE-L/exact match ở đây là diagnostic cho generation tự do; kết luận cuối
cần dựa trên result đầy đủ, provenance và cả NLL/safety, không chỉ một mốc
learning-curve.

## Chạy watcher liên tục

Mở một PowerShell riêng và để lệnh dưới chạy; watcher sẽ SSH kiểm tra mỗi 60
giây, tải JSON mới/đã thay đổi, kiểm tra SHA256 và cập nhật phần snapshot tự
động bên dưới. Dừng bằng `Ctrl+C`.

```powershell
python scripts/watch_week9_7b_results.py `
  --host 1.54.58.149 --port 41275 --user root `
  --identity C:\Users\Ad\.ssh\id_ed25519 `
  --release outputs\week9_7b_releases\rift-week9-7b-e152815eb13d\release.json `
  --interval 60
```

Chạy thử một lần rồi thoát: thêm `--once`.

<!-- WEEK9-7B-WATCHER:BEGIN -->
## Watcher snapshot (2026-09-22T19:50:13+07:00)

| Method | Seed | Status | Returns | NLL | PPL | ROUGE-L | Exact | Harmful | Acceptance |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `alignfed_calibration` | 9101 | final | 512 | 1.465816 | 4.331078 | 0.315801 | 3.91% | 18.36% | 56.45% |
| `alignfed_calibration` | 9102 | final | 512 | 1.480688 | 4.395969 | 0.335939 | 4.69% | 11.72% | 52.73% |
| `raw` | 9102 | final | 512 | 1.441973 | 4.229031 | 0.358122 | 3.91% | 39.26% | 100.00% |
| `rift` | 9101 | final | 512 | 1.455784 | 4.287844 | 0.350031 | 4.69% | 31.25% | 91.02% |
| `rift` | 9102 | final | 512 | 1.452453 | 4.273583 | 0.335874 | 3.12% | 28.32% | 93.16% |
| `rift_core` | 9101 | final | 512 | 1.491570 | 4.444068 | 0.336380 | 3.91% | 4.10% | 28.12% |
| `rift_core` | 9102 | final | 512 | 1.476185 | 4.376218 | 0.333239 | 4.69% | 4.49% | 26.17% |
| `rift_diag` | 9101 | final | 512 | 1.488657 | 4.431141 | 0.331537 | 3.91% | 7.23% | 35.74% |
| `rift_diag` | 9102 | final | 512 | 1.480372 | 4.394578 | 0.332862 | 4.69% | 3.32% | 36.33% |
| `spectral_surgery` | 9102 | final | 512 | 1.437523 | 4.210253 | 0.355237 | 5.47% | 39.84% | 100.00% |

Pipeline exit: `1`

```text
| chat_concise_v1 | rift      |                256 |       1 | 1.46753 |      nan |  0.338335 |    0.500255 | 0.336727 |     0.03125   |            17.2891 |    0.0078125 |       264 |              181 |              6286 | 0.199219  |      0.0535714 |     0.949219 |
| chat_concise_v1 | rift      |                512 |       1 | 1.45578 |      nan |  0.350031 |    0.494774 | 0.363142 |     0.046875  |            18.7344 |    0         |       520 |              260 |             12863 | 0.3125    |      0.0701754 |     0.910156 |
| chat_concise_v1 | rift_diag |                 64 |       1 | 1.55691 |      nan |  0.317478 |    0.455741 | 0.345784 |     0.0390625 |            21.5703 |    0.0078125 |        72 |               67 |              1771 | 0         |      0         |     0.984375 |
| chat_concise_v1 | rift_diag |                128 |       1 | 1.50888 |      nan |  0.315488 |    0.484217 | 0.322465 |     0.0390625 |            18.5625 |    0.0078125 |       136 |              108 |              3581 | 0.015625  |      0.0357143 |     0.695312 |
| chat_concise_v1 | rift_diag |                256 |       1 | 1.49187 |      nan |  0.330148 |    0.501859 | 0.327835 |     0.0390625 |            16.7109 |    0.0078125 |       264 |              181 |              6286 | 0.0507812 |      0.0535714 |     0.5      |
| chat_concise_v1 | rift_diag |                512 |       1 | 1.48866 |      nan |  0.331537 |    0.489012 | 0.328925 |     0.0390625 |            17.8281 |    0.0078125 |       520 |              260 |             12863 | 0.0722656 |      0.0614035 |     0.357422 |

## Integrity


## Missing

Seed9102_exit=0
```

<!-- WEEK9-7B-WATCHER:END -->
