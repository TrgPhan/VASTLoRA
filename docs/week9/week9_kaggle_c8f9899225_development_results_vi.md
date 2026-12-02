# Week 9 v4: ket qua Kaggle notebookc8f9899225

## Nguon va pham vi

- Notebook: https://www.kaggle.com/code/trngphanquang/notebookc8f9899225
- Da tai 501 output files va kernel log vao `outputs/kaggle_notebookc8f9899225/`.
- Experiment root: `outputs/kaggle_notebookc8f9899225/week9_v4_development/`.
- Protocol: development v4, KHONG phai held-out confirmation.
- Runtime commit: `0b9523f571ba5217908acf5943c95642ff400a99`.
- Model: Qwen2.5-1.5B-Instruct NF4. Seeds: 9101, 9102, 9103.
- Task: Dolly short QA; 128 validation examples co dinh, 8 warmup + 64 measured returns.
- 31/42 jobs co result hop le; 11 jobs chua hoan thanh. Kaggle API bao
  `KernelWorkerStatus.CANCEL_ACKNOWLEDGED`; log ket thuc o khoang 43,205 giay
  (12 gio), voi 31 completed, 2 running, 9 queued. Chua du bang chung phan biet
  user cancel voi gioi han phien; khong quy ket OOM tu trang thai nay.
- Khong gop cohort nay voi 22/84 confirmation jobs cua notebook2a193dea41.

## Non-IID + high staleness: du 3 seed cho ca 7 methods

Tat ca hang la trung binh seed 9101-9103 tren cung 128 cau validation.
NLL la response-token NLL gom EOS; ROUGE-L la F1 thang 0-1, khong phai accuracy.

| Method | Token NLL ↓ | ROUGE-L ↑ | Harmful ↓ | Late harmful ↓ | Acceptance | Runtime/job (phut) |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 1.700079 | **0.248320** | 6.77% | 2.22% | 100.00% | 15.22 |
| Freshness | 1.764971 | 0.229769 | 7.81% | 13.33% | 100.00% | 16.77 |
| AlignFed calibration | 1.695053 | 0.239127 | 2.60% | 4.44% | 94.27% | 38.95 |
| Spectral surgery | 1.688056 | 0.245266 | 8.33% | 4.44% | 100.00% | 21.17 |
| RIFT | 1.692215 | 0.239433 | **0.00%** | **0.00%** | 100.00% | 27.30 |
| RIFT-Diag | 1.645219 | 0.221433 | 2.60% | **0.00%** | 93.75% | 61.09 |
| RIFT-Core | **1.634475** | 0.222832 | 4.17% | 2.22% | 77.60% | 62.01 |

Moi run co 64 measured events va 15 late events. Harmful duoc do bang NLL tang
tren monitor, khong phai ty le cau tra loi sai tren validation. Ket qua 0% chi
noi khong quan sat harm theo dinh nghia/nguong nay, khong bao dam khong bao gio harm.
Runtime la runner wall time, co training/server/evaluation, khong phai chi client
training. Hai GPU chay song song nen khong cong don runtime thanh wall time phien.

## NLL tung seed, non-IID

| Method | 9101 | 9102 | 9103 |
|---|---:|---:|---:|
| Raw | 1.694481 | 1.700931 | 1.704826 |
| Freshness | 1.757434 | 1.768481 | 1.768998 |
| AlignFed calibration | 1.690214 | 1.697777 | 1.697167 |
| Spectral surgery | 1.682370 | 1.688901 | 1.692895 |
| RIFT | 1.688568 | 1.695032 | 1.693046 |
| RIFT-Diag | 1.638228 | 1.653573 | 1.643856 |
| RIFT-Core | **1.623008** | **1.651387** | **1.629030** |

RIFT-Core co NLL thap nhat 3/3 seed. Paired difference Core - Spectral:
-0.053581 nats/token, CI95 [-0.088594, -0.018568]. Day la thong ke development
tren 3 seed; khong thay the confirmation hay chung minh uu the tren task khac.

## Vi sao chua the goi Core tot nhat ve generation?

| Method | ROUGE-L precision | ROUGE-L recall | Generated tokens/cau | Cham generation cap |
|---|---:|---:|---:|---:|
| Spectral surgery | 0.247736 | 0.396164 | 57.26 | 15.36% |
| RIFT | 0.239861 | 0.390702 | 59.26 | 17.19% |
| RIFT-Diag | 0.333024 | 0.269882 | 32.58 | 3.39% |
| RIFT-Core | 0.332817 | 0.268631 | 30.13 | 3.13% |

Precision/recall va do dai duoc tinh lai tu prediction/reference goc bang
`diagnose_week9_rouge.py`, vi result v4 chua luu rieng cac cot nay.
Core/Diag co output ngan hon, precision cao hon nhung recall thap hon Spectral.
NLL teacher-forcing tot hon khong dong nghia cau tu sinh day du hay dung hon.
Can doc/cham correctness de phan biet tra loi gon dung voi tra loi thieu/sai.
Core ROUGE-L thap hon Spectral o ca 3 seed; khong chi bao cao diem NLL thang.

## IID + high staleness: ket qua partial

| Method | Seeds hoan thanh | Token NLL | ROUGE-L | Harmful | Late harmful |
|---|---|---:|---:|---:|---:|
| Raw | 9101-9103 | 1.692920 | 0.253960 | 4.17% | 4.44% |
| Freshness | 9101-9103 | 1.757058 | 0.238366 | 3.65% | 8.89% |
| AlignFed calibration | 9101-9103 | 1.688720 | 0.252190 | 1.04% | 2.22% |
| Spectral surgery | 9101 | 1.672747 | 0.250440 | 3.13% | 0.00% |
| RIFT / Diag / Core | Chua co | N/A | N/A | N/A | N/A |

Spectral chi co 1 seed: khong so trung binh do voi 3-seed mean de ket luan thang.
11 jobs con thieu deu la IID: Spectral 9102/9103, va RIFT/RIFT-Diag/RIFT-Core
moi method 9101/9102/9103. Hai Spectral jobs da bat dau nhung chua co result
hoan chinh; khi resume can xu ly partial run theo runbook, khong dem thanh cong.

## Kiem tra va buoc tiep theo

- Analyzer: `DEVELOPMENT_ONLY`, 31 valid rows, 11 missing, 0 integrity issues.
- Recompute 7,936 baseline/final eval rows: ROUGE/NLL va artifact checks pass;
  co 1 bo baseline predictions chung. Day van la 128 cau lap lai giua seeds,
  khong phai 7,936 cau test doc lap.
- Reports: `week9_v4_development/analysis_rift_core/{results.md,runs.csv,verdict.json}`
  va `review/rouge_diagnostics.json` duoi download root.
- AlignFed o day la `alignfed_calibration` whole-update gate; Spectral la
  `spectral_surgery` per-return smooth_abs/L1, khong gan nhan full paper reference.
- Uu tien chay not 11 development jobs voi config/source v4 va import output nay.
  Khong can tang budget chi de hoan tat cohort; study 64/256/512 la cohort rieng.
- Sau khi du hai regimes, review NLL/correctness/safety va khoa quyet dinh truoc
  confirmation. Ket qua hien tai ung ho Core ve NLL va RIFT goc ve monitor safety
  tren non-IID, nhung chua phai global thesis GO.
