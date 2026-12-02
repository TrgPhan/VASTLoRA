# QNLI Held-out Merge Results

Ngay chay tong hop: 2026-09-10

Nguon Kaggle: `trngphanquang/notebook1b2a176791`

Output tai ve: `outputs/kaggle_downloads/notebook1b2a176791`

Output da merge: `outputs/rift_core_confirmation_v3_1_5b/qnli/noniid_high_staleness`

Sau khi merge, QNLI held-out da du `48/48` runs: 8 methods x 6 seeds.

## Accuracy

| Method | Runs | Mean accuracy | Std | Best seed | Best accuracy |
|---|---:|---:|---:|---:|---:|
| raw | 6 | 74.658% | 9.710 | 6105 | 81.641% |
| freshness | 6 | 74.593% | 6.616 | 6103 | 80.371% |
| fedrot | 6 | 73.014% | 4.079 | 6101 | 77.734% |
| spectral_surgery | 6 | 74.023% | 10.501 | 6105 | 81.934% |
| alignfed_calibration | 6 | 79.492% | 2.225 | 6102 | 81.348% |
| rift | 6 | 79.329% | 1.517 | 6102 | 80.957% |
| rift_diag | 6 | 80.680% | 0.721 | 6102 | 81.348% |
| rift_core | 6 | 80.843% | 1.065 | 6105 | 82.227% |

## Class NLL

| Method | Runs | Mean class NLL ↓ | Std | Best seed | Best class NLL ↓ |
|---|---:|---:|---:|---:|---:|
| raw | 6 | 0.601147 | 0.265166 | 6105 | 0.414177 |
| freshness | 6 | 0.541523 | 0.148201 | 6103 | 0.429280 |
| fedrot | 6 | 0.529501 | 0.055123 | 6101 | 0.470164 |
| spectral_surgery | 6 | 0.640903 | 0.317734 | 6105 | 0.413243 |
| alignfed_calibration | 6 | 0.444717 | 0.032554 | 6103 | 0.417487 |
| rift | 6 | 0.441927 | 0.020712 | 6102 | 0.420107 |
| rift_diag | 6 | 0.427704 | 0.011417 | 6103 | 0.420150 |
| rift_core | 6 | 0.423123 | 0.018457 | 6105 | 0.395742 |

## Harmful Updates

| Method | Runs | Harmful ↓ | Late harmful ↓ |
|---|---:|---:|---:|
| raw | 6 | 56.25% | 38.10% |
| freshness | 6 | 51.56% | 28.57% |
| fedrot | 6 | 54.69% | 35.71% |
| spectral_surgery | 6 | 56.77% | 40.48% |
| alignfed_calibration | 6 | 17.71% | 11.90% |
| rift | 6 | 25.52% | 21.43% |
| rift_diag | 6 | 11.98% | 4.76% |
| rift_core | 6 | 12.50% | 19.05% |

## Per-seed Accuracy Winners

| Seed | Best method | Accuracy |
|---:|---|---:|
| 6101 | alignfed_calibration | 81.055% |
| 6102 | rift_core | 81.445% |
| 6103 | raw | 81.152% |
| 6104 | rift_diag | 80.371% |
| 6105 | rift_core | 82.227% |
| 6106 | rift_core | 81.152% |

## Verdict Tam Thoi

QNLI held-out sau merge ung ho RIFT-core/RIFT-diag hon ban RIFT goc:

- `rift_core` co mean accuracy cao nhat: 80.843%.
- `rift_core` co mean class NLL thap nhat: 0.423123.
- `rift_diag` co late harmful thap nhat: 4.76%.
- `rift_core` thang accuracy 3/6 seeds; `rift_diag` thang 1/6 seeds.

Luu y provenance:

- Cung commit `5d34c8414b295d8a013658d8fd94355063033db9`.
- Mot phan run local cu co `git_worktree_dirty=true`; cac job Kaggle moi cho `rift_diag`/`rift_core` va phan con lai cua `rift` sach hon.
- Moi run chi co `late_event_count=7`; neu strict gate yeu cau toi thieu 8 late events thi gate safety coverage van can duoc ghi chu.
