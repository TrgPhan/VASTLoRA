# RAVAN async: notebook held-out theo data protocol Week 8

## Cap nhat stability v2 (2026-09-13)

Da apply audit NLL thanh cac profile co the chay rieng. **Chua chay training 1.5B
cho profile moi; chua the khang dinh LR/batch moi cai thien Acc/NLL.**
Notebook duoc tao lai voi source bundle moi. Mac dinh `RUN_MODE="smoke"`,
`PROFILE="conservative"`, GPU `[0, 1]`, microbatch 1.

| Profile | LR | Accumulation | Aggregation | Environment |
|---|---:|---:|---|---|
| legacy | 2e-4 | 1 | stale-state interpolation | non-IID/high staleness cu |
| lr_only | 5e-5 | 1 | stale-state interpolation | nhu legacy |
| conservative | 5e-5 | 4 | stale-state interpolation | nhu legacy |
| delta | 5e-5 | 4 | current + w*(returned-base) | nhu legacy |
| equal_speed | 5e-5 | 4 | stale-state interpolation | non-IID, compute times [1,1,1,1] |
| iid | 5e-5 | 4 | stale-state interpolation | IID, compute times cu |

`delta` duoc ghi method `ravan_async_delta`. Equal-speed khong phai synchronous
RAVAN: van la immediate async, co cac luot cung thoi diem xu ly theo thu tu simulator.
Khong profile nao tu dong them RIFT gate hay hoc tren calibration.

Chon `LEARNING_RATE`/`ACCUMULATION` trong settings neu muon override profile.
`None` su dung gia tri trong profile. `RETURN_MULTIPLIER=1` giu 8+32 returns;
gia tri 4 tao 32+128 returns cho doi chung cung so mau hoc.
Smoke luon rut gon con 1+3 returns bat ke multiplier.

| RUN_MODE | Seeds | Eval | Jobs khi du 4 tasks |
|---|---|---:|---:|
| smoke | 6101 | 8 | 4 |
| development | 4101-4103 | 512 | 12 |
| confirmation | 6101-6106 | 1024 | 24 |

Development SST-2 dung official validation, van loai 1024 train-heldout cu
offset 4096 khoi pool client. QNLI/MNLI dung dev offset 1024, confirmation
offset 2048 voi cung eval shuffle seed; hai cua so khong trung nhau.
Confirmation la **historical retest** vi cohort nay da duoc xem ket qua.

Thu tu chay: smoke -> development -> chot profile/LR -> confirmation.
De tach tung yeu to: legacy vs lr_only; lr_only vs conservative; conservative
vs delta/equal_speed/iid. Accumulation 4 hoc 160 luot mau trong 40 returns,
gap 4 lan legacy. De co doi chung cung 160 luot mau, chay lr_only voi
RETURN_MULTIPLIER=4; day la budget theo mau, khong con cung so returns.
Tang batch trong client chi co mot nhan **khong tu giai quyet label imbalance**.
Neu muon so voi RIFT/AlignFed/Spectral o `equal_speed` hoac `iid`, can chay
doi thu trong cung environment va budget; khong ghep voi so confirmation cu.

Moi lan doi settings, chay lai tu cell settings. Output root chua hash cua
settings va source bundle; worker nhan day du overrides. Resume chi reuse ket
qua cung source/config/artifact hashes. Khong import result schema v1 vao v2.
`TASKS` cho phep chon it task hon; `MAX_JOBS` chi gioi han job moi, khong doi
danh sach seeds trong ledger. MNLI-m/mm la hai eval views cua cung training task.

Lenh local, chi tao ke hoach (khong load model/train):

```powershell
python scripts/run_ravan_confirmation.py --mode development --profile conservative --output-root outputs/ravan_v2_dev_conservative --dry-run
python scripts/run_ravan_confirmation.py --mode confirmation --profile conservative --output-root outputs/ravan_v2_confirmation_conservative --dry-run
```

Khi san sang train, bo `--dry-run` va them `--gpu 0` (hoac `--gpu 0 --gpu 1`
tren Kaggle). Moi profile/override phai co output root rieng khi dung CLI.

File config profile: `configs/ravan_async_stability_study.json`.
Log moi gom `training_labels`, `monitor_class_nll`, `local_delta_norm`,
`stale_drift_norm`, `server_step_norm`, `server_state_norm`, `scale_max_change`.
`result.json` co `client_label_counts`, per-class final Acc/NLL va budget mau
thuc hoc. `results.md` van co 3 bang Acc/NLL/Harmful, kem per-class va budget.
Notebook tao them `prediction_audit.json` truoc khi zip neu da co job hoan thanh.

Norm update duoc tinh tu core trong frozen orthonormal bases, khong materialize
dense model weights. Per-class monitor dung cung forward da tinh mean monitor,
khong phat sinh them mot evaluation rieng hay anh huong quyet dinh update.

## Pham vi

Notebook: `notebooks/kaggle_qwen_1_5b_ravan_async_heldout.ipynb`.
Runner: `scripts/run_ravan_confirmation.py`.
Operator: `src/riftlora/scale/ravan.py`.

Chi chay RAVAN voi profile da chon. **Khong co FedSteer full trong notebook nay.**
`fedsteer_cache` cu chi la diagnostic projection, khong co inactive-client replay;
khong doi ten no thanh full paper baseline. Neu yeu cau giu nguyen toan bo protocol
paper, khong phai chi adapter/operator, notebook nay cung khong phai reproduction do.

## Fidelity va adaptation

Nguon: [RAVAN arXiv:2506.05568v2](https://arxiv.org/html/2506.05568v2),
Eq. 7-8, orthogonal initialization va random head selection.

Giu: nhieu head `s_i B_i H_i A_i`; frozen A/B; H zero ban dau; reset scale=1
khi dispatch; hoc H va scale; upload tich sH; khong average scale va H rieng.
QR tao orthonormal bases tu Gaussian, tuong duong muc tieu Gram-Schmidt.
Random selection la mot variant trong paper, khong phai gradient-based selection.

Thay doi cong khai: round-wise averaging -> selected-head immediate async interpolation:

```text
w = server_update_weight * exp(-freshness_lambda * staleness)
H_server_new = (1-w) * H_server_current + w * (sH_client_return)
```

Head khong duoc client train thi server giu nguyen, khong ghi de bang stale state.
Profile delta chi cong local innovation cua selected heads, khong co stale rollback.
Optimizer van reset moi return, local_steps=1. LR/accumulation duoc ablate minh bach,
khong phai tuned paper recipe. Persistent Adam state chua duoc them vi head subset
va scale reset can mot protocol optimizer rieng.
Do do ket qua kem o budget ngan khong chung minh RAVAN paper kem.

## Giu va khong giu tu confirmation cu

Legacy confirmation giu Qwen2.5-1.5B revision, NF4, q_proj/v_proj, prompt/label mapping, splits,
512 client examples, 24/48/48 reserved calibration/gate/monitor, partition,
4 clients, compute times [1,2,5,10], 8 warmup + 32 measured returns, 1024 eval.
SST-2 la custom train-heldout, khong phai official GLUE test.
Tat ca seeds 6101-6106 duoc giu: 4 eval views x 6 seeds = 24 jobs.
MNLI-m/mm khong duoc coi la hai train tasks doc lap.

RAVAN khong hoc tren calibration-gradient/gate. Van reserve chung de client pool
va monitor trung voi setup cu. Dung chinh helper prepare_data cua repo.
Data sampling RNG va head-selection RNG tach biet. Log train draws, partition,
content hashes va trace hash cho kiem tra pairing; khong chi dua vao cung seed.

Khac: rank budgets [2,4,8,4] duoc map thanh active heads [1,2,4,2]. Voi moi layer,
chon r lon nhat sao cho K*(r*r+1) <= rank_LoRA*(input_dim+output_dim), dong thoi
4*r <= min(input_dim,output_dim) de dam bao orthogonal bases.
Bao cao actual budget tung layer. Khong ep effective rank cua RAVAN ve 8;
khong co server SVD recompression. Vi vay day la parameter-budget comparison,
**khong phai equal rank/memory/runtime comparison**.
Warmup cung RAVAN operator, khong nap checkpoint warmup LoRA vao RAVAN.
Ket qua cu chi la historical reference; khong tu dong merge hoac ket luan GO.

## Chay Kaggle

1. Bat Internet, GPU T4 x2; mo notebook moi da regenerate.
2. Giu `RUN_MODE="smoke"`: 4 tasks x 1 seed, 4 returns, 8 eval; khong dung lam ket qua nghien cuu.
3. Doi `RUN_MODE="development"` de test profile; sau khi chot, doi thanh `confirmation`: 24 jobs.
4. `MAX_JOBS=None` chay tat ca job thieu; dat so duong de gioi han job moi.
5. Luu ZIP output. Khi resume session khac, attach output lam Kaggle Dataset va
   dat `RESUME_ROOTS` vao folder chua cac task folders tu cung bundle/mode.

Moi GPU chi chay mot job, khong sharding hay cong VRAM thanh 32GB.
OOM/failure dung workers; khong tu dong giam sample/rank/batch hay thay doi method.
Job chua xong restart tu dau; khong ho tro mid-training resume.
File lock ngan hai launcher chay de trong cung output root.

## GitHub va source bundle

Base GitHub: `TrgPhan/VASTLoRA`, commit `ca4ceddc3126826326366b6965c353b8ea574a88`.
Da kiem tra commit nay la remote HEAD khi dong goi.
Code moi chua push. Notebook kem source bundle nen van chay duoc tren base commit
do; kiem tra SHA256 truoc khi overlay. Khong can tai source tu repo chua publish.
Output luu source bundle, base commit, implementation fingerprint va pip freeze.
Git checkout sau overlay co the dirty: day la explicit snapshot, khong gia clean commit.
Khong chua credentials, model weights hay ket qua training trong bundle.

Sau khi sua bundled source, tao lai notebook:

```powershell
python scripts/build_ravan_notebook.py
python -m pytest tests/test_ravan_confirmation.py tests/test_ravan_notebook.py -q
```

## Output va verification

`results.md`: 3 bang Accuracy, Class NLL, Harmful (kem Late harmful/count).
`runs.csv`: ket qua tung seed; `completion.json`: job xong/thieu.
Moi run co `result.json`, baseline/final eval CSV, events CSV va SHA256 artifacts.
Resume chi skip khi config/source/CSV integrity phu hop; khong skip dua vao ten folder.
Late harmful = null neu chua co late return, khong gan 0 gia.
Safety tinh tren 32 measured returns, epsilon=1e-6, late_tau=4 nhu v3.
Lich legacy/conservative/delta voi multiplier=1 chi co 7 late returns/seed: van la han che coverage cua cohort cu,
khong the coi notebook nay tu dong dat strict safety gate toi thieu 8.
Runtime metric gom baseline/initial monitor/train/monitor/final evaluation,
khong gom loading; khong so truc tiep voi timer khac scope cua run cu.

Da test algebra va offline tiny-Qwen/PEFT tren ca 4 task mappings; da dry-run confirmation va development.
Da test them tiny-Qwen NF4 tren GPU local voi gradient checkpointing, mot buoc
backward/optimizer; frozen backbone va inactive heads giu nguyen sau lazy dtype init.
24/24 confirmation v1 cu da co ket qua tai `outputs/week9_ravan_confirmation_heldout`.
Ban v2 moi chi test nhe/dry-run; chua co accuracy confirmation moi cho cac profile.

Verification v2: 24 tests pass (`test_ravan_confirmation.py` va
`test_ravan_notebook.py`), bao gom dry-run tu source bundle giai nen, truyen
overrides vao worker, delta khong rollback khi client khong hoc them, va
tiny-Qwen cho cac profile moi. Kiem tra them SST-2 cached revision that voi
seed 4101: dev/confirmation co cung client pool, calibration, monitor va
partitions; eval lan luot 512 validation va 1024 train-heldout.
Chua chay notebook end-to-end tren T4; chua do VRAM/runtime 1.5B cua accumulation moi.
