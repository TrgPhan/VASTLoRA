# RIFT-Core: goi doi chung va confirmation bo sung

Cap nhat: 2026-09-28. Day la protocol/code moi, KHONG phai ket qua moi.
Chua chay training 1.5B/7B trong lan trien khai nay. Khong sua bang Week8
de thay so lieu cu, khong doi seed theo winner, khong hua paper se duoc accept.

Ban v2 da xu ly overlap theo nhom noi dung: chuan hoa NFKC + whitespace,
reserve ca dev/confirmation content groups, loai khoi train/calibration/monitor
toan bo row cung nhom, va giu seed8202. Real-data preflight 36/36 pass.
125 tests regression/theory/notebook pass; day van la verification cua code va
data-preflight, khong phai ket qua training hay data certificate.

## 1. Muc tieu va gioi han

Bo sung bang chung cho [paper narrative](rift_core_paper_narrative_vi.md),
uu tien phan biet loi ich cua core repair voi hoc them tren du lieu server.
Khong mo rong sang Dolly hay them doi thu chi de tang so luong.

| Khoang trong | Code/doi chung | Co the ket luan sau khi chay |
|---|---|---|
| Full core hay chi can diagonal? | core vs diag, cung gate | Loi ich cua off-diagonal trong protocol nay |
| Repair hay chi filtering/selection? | core vs no_repair, radius=0 | Loi ich cua fitting khi cung anchor/gate |
| Co phai chi la server supervised learning? | core vs server_lora | So voi ordinary A/B fitting voi cung labeled examples/steps/gate |
| Client co dong gop khong? | server_only | Diagnostic; khong phai baseline FL main |
| Radius theo age co ich? | core vs core_constant, suite delay | Component ablation theo tung regime; khong tu dong chung minh correction |
| Khac objective client/server gay ra gain? | suite objective | Tat ca methods trong suite dung client class NLL |
| Cherry-picking, split, provenance? | manifest + audit + paired analyzer | Kiem tra run hien tai; khong tu xoa lich su tuning cu |

`server_lora` va `server_only` la controls tu xay dung, KHONG gan ten paper.
FedAvg/FlexLoRA/FLoRG va cac adapted baselines da co van la phan comparison
khac; goi nay khong thay the chung, cung khong chung minh full-paper fidelity.

## 2. Co che va cong bang

- `core`: thuat toan hien tai, fit core trong incoming U/V span, Adam 3 steps,
  LR .03, proximal .01, radius .5/sqrt(1+age/8).
- `diag`: cung setting, chi hoc duong cheo.
- `no_repair`: radius=0; van tinh 3 optimization steps roi project ve anchor,
  de khong cho baseline it query/fit work hon. Khong dung runtime nay de
  khang dinh pure positive filter cham nhu Core.
- `core_constant`: radius=.5 khong phu thuoc age; cac tham so khac giu nguyen.
- `server_lora`: tao rank-capped raw aggregate, fit A/B khong gioi han trong
  incoming span, Adam 3 steps, LR .0002, clip=1. Return innovation duoc chia
  server weight de gate khong nhan eta lan thu hai. Khoi tao free A directions
  de B=0 van hoc duoc; restore model/grad/train modes sau candidate fitting.
- `server_only`: khong train client, warmup la no-op; fit A/B tu current
  server tai cac measured opportunities. Cung so lan fit, NHUNG khong co FL
  warmup hay initialization giong cac FL methods: chi la diagnostic.
- Core/Diag/no_repair/server_lora: cung positive-filter comparator tai scale1,
  repair scales [1,.5,.25], gate `min_risk`, freshness fallback off. Server-only
  comparator la no-op. Moi measured event co 4 candidate queries + 1 current
  query, ke ca empty update; no-op khong tinh la accepted.
- Shared gate KHONG co nghia ordinary control hoan toan khong dung filtering:
  gate co the chon positive-filter comparator. Can ghi day du ten control.
- Gradient24, gate48, monitor48 la cac split rieng; fitting chi dung gradient,
  gate chi selection, monitor chi do harmful. Eval khong tham gia optimization.
- Raw khong dung server labels/gate: do la unassisted reference, khong phai
  matched server-resource baseline. Co ghi ro exposure va query counts.
- Cung examples/steps khong dong nghia cung FLOPs, wall time hay so parameters.
  Log fit seconds/backward calls/examples seen/parameters, gate queries,
  score calls, client steps; chua co profiler FLOPs hay equal-walltime study.

Default thuat toan/config cu khong doi. Audit, fixed query budget, no-op fix va
client-objective control la opt-in cho study moi. Metadata effective gate
ghi policy runtime, khong nham voi legacy keys ke thua trong config.

## 3. Matrix va ngan sach

Spec: [rift_core_causal_study.json](../../configs/rift_core_causal_study.json).
Notebook Kaggle: [kaggle_qwen_1_5b_rift_causal_confirmation.ipynb](../../notebooks/kaggle_qwen_1_5b_rift_causal_confirmation.ipynb).
Ke thua pinned Qwen2.5-1.5B-Instruct NF4 va GLUE revision tu Week8.
4 clients, ranks [2,4,8,4], server rank8, immediate async buffer1.
Train512/client-pool tong, local1 step/arrival, 8 warmup + 96 measured returns.
96 returns la ngan sach co dinh, KHONG phai chung nhan hoi tu.

| Phase | Seeds | Eval/view | Ghi chu |
|---|---|---:|---|
| smoke | 8101 | 8 | train16, warmup1 + measured2, grad/gate/monitor2 |
| development | 8101-8103 | 512 | Duoc chon hyperparameters, khong goi held-out |
| confirmation | 8201-8206 | 1024 | Freeze truoc, can audit note ve split/selection history |

| Suite | Variants | Regimes | Dev jobs / confirmation jobs, du 4 views |
|---|---|---:|---:|
| attribution | core, diag, no_repair, server_lora, server_only, raw | 1 | 72 / 144 |
| delay | core, core_constant, diag, raw | 4 | 192 / 384 |
| objective | core, diag, server_lora, raw | 1 | 48 / 96 |
| tuning | Core LR {.01,.03,.06}; A/B LR {.00005,.0002,.0008} | 1 | 72 / khong cho confirmation |

Tasks: SST-2, QNLI, MNLI-m, MNLI-mm. MNLI co hai views cua cung task family,
KHONG phai hai independent replications. Moi task/view la job rieng hien tai.
Chay QNLI smoke/development truoc, KHONG can launch toan bo 600+ jobs ngay.
Attribution la uu tien; delay chi bat buoc neu muon claim age-specific benefit.

Delay factorial: IID/label-shard x balanced/high latency. Balanced latency
van co stale updates. Doi compute times con doi tan suat client tham gia:
day la system-regime comparison, KHONG phai pure intervention chi vao age.
Khong claim fixed-age causal correction khi chua co thiet ke tach confound nay.

## 4. Audit data truoc confirmation

Dev/conf eval offsets: SST2 8192/9216 (reserved train), QNLI 0/3072,
MNLI-m/mm 0/4096. Ca HAI SST2 windows bi loai khoi train/calibration/monitor
trong moi phase; v2 tiep tuc loai theo content group da chuan hoa, do do doi
phase khong lam thay doi eligible train pool.

Runner luu source IDs, row/content hashes, partition indices, complete trace,
dependency versions. Fail som khi co source/exact-content overlap giua cac
split da chon. Khong tu dong xoa rows hoac doi seed sau khi thay ket qua.
Chua kiem tra semantic duplicate, shared question/premise groups, truncated
prompt equivalence, hay model pretraining contamination.

Offset/seed moi KHONG tu dong tao held-out doc lap. Truoc confirmation:
1. So voi selected IDs cua cac run/history cu, dam bao eval chua dung de tune.
2. Neu khong recover du history, goi la prospective/repeated evaluation co
   gioi han, khong viet independent held-out; hoac chon pool chua tung xem.
3. Chot hypotheses, metric chinh, suites/tasks/seeds, LR selection tren DEV.
4. Luu note that ve audit; runner chi bat buoc note, khong xac nhan noi dung.

Chon LR bang mean class NLL tren tat ca dev seeds da khai bao (Accuracy la
secondary), ngan sach tuning 3 candidates/method. Sua ban copy spec truoc
freeze; giu `core`/`server_lora` canonical names cho selected settings.
Khong tune tiep sau khi xem confirmation; neu thay method thi phai tach study.

## 5. Cach chay

Tu repo root trong environment da co scale dependencies. Kiem tra smoke
khong train truoc:

```powershell
python scripts/run_rift_causal_study.py --phase smoke --task qnli --dry-run
python -m pytest tests/test_rift_causal_study.py tests/test_core_repair.py -q
```

Freeze smoke, xem pending, roi chi execute khi san sang training:

```powershell
python scripts/run_rift_causal_study.py --phase smoke --task qnli --freeze outputs/causal_manifests/smoke_qnli.json
python scripts/run_rift_causal_study.py --execute outputs/causal_manifests/smoke_qnli.json --dry-run
python scripts/run_rift_causal_study.py --execute outputs/causal_manifests/smoke_qnli.json
```

Development tuning hoac attribution: doi `--phase development`,
`--suite tuning` hoac `--suite attribution`; them `--task qnli` de gioi han.
Mac dinh KHONG `--task` se gom du ca 4 views. `--variant` co the lap lai
nhung chi subset cua suite da khai bao. Khong bao gio chon theo seed thang.

Sau audit va dev selection, confirmation (144 jobs attribution):

```powershell
python scripts/run_rift_causal_study.py --phase confirmation --suite attribution --heldout-audit-note "DUONG_DAN_DEN_AUDIT_DA_HOAN_THANH_VA_KET_LUAN_TRUNG_THUC" --freeze outputs/causal_manifests/confirmation_attribution.json
python scripts/run_rift_causal_study.py --execute outputs/causal_manifests/confirmation_attribution.json --dry-run
python scripts/run_rift_causal_study.py --execute outputs/causal_manifests/confirmation_attribution.json
python scripts/analyze_rift_causal_study.py --manifest outputs/causal_manifests/confirmation_attribution.json --output-root outputs/rift_core_causal_v2 --report outputs/rift_core_causal_v2/confirmation_report.md
```

Chuoi AUDIT o tren la placeholder, KHONG phai mot audit hop le.
Khong `--execute` thi runner chi build/validate/freeze, khong train.
`--execute` doc jobs tu manifest; khong doi mode/task/variant luc resume.

T4x2: 2 processes, moi process 1 GPU; hai lenh duoi chay o hai terminal Linux.
Khong pool thanh 32GB cho mot model; chua benchmark VRAM cua full1.5B moi
tren may dich nen can smoke truoc. Khong tu dong doi logic khi OOM.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_rift_causal_study.py --execute outputs/causal_manifests/confirmation_attribution.json --shard-count 2 --shard-index 0
CUDA_VISIBLE_DEVICES=1 python scripts/run_rift_causal_study.py --execute outputs/causal_manifests/confirmation_attribution.json --shard-count 2 --shard-index 1
```

Runner dung process tuan tu trong moi shard; can cung source/environment.
Result/log/config o `outputs/rift_core_causal_v2/<phase>/<suite>/<task>/<regime>/<variant>/<variant>_seed<seed>/`.
Theo doi `run.log` va GPU monitor; result chi la completed khi dung protocol
va co du measured returns/finite metrics.

## 6. Freeze, resume va loi

- Freeze luu full resolved configs, source hashes, companion `.sources.zip`
  gom ca Python source chua commit. Khong ghi de manifest/archive da ton tai.
- Archive source KHONG gom model weights/datasets/installed wheels. Can luu
  environment/pip freeze cua may chay va model/data revisions de tai lap.
- Source doi sau freeze: refuse execution. Restore release source da freeze
  trong checkout rieng, hoac review/freeze study moi; khong bypass hash check.
- Complete dung fingerprint: SKIP. Result cu sai config/source/protocol hoac
  metrics nonfinite: fail, khong overwrite. Khong reuse 32-return rows cu.
- Interrupted job khong co result: chay lai TU DAU, khong resume optimizer.
  Resolved config phai giong. Append log de giu vet lan chay loi.
- Exclusive running.lock ngan duplicate launch. Neu kill de lai lock, kiem
  tra PID/process/host da dung that roi moi xoa lock thu cong, khong xoa bulk.
- OOM/subprocess failure: dung shard va bao loi; khong auto skip failure,
  doi seed, giam data hay bien OOM thanh mot ket qua completed.
- Analyzer tu choi paired data/schedule/partition/dependency mismatch.
  Phai dung root cua run hien tai; config fingerprint bo qua output path.

## 7. Doc ket qua va tieu chi

Analyzer xuat 3 bang Accuracy, Class NLL, Harmful va JSON chi tiet paired
Core-minus-control, all seeds, missing jobs, cost/exposure/acceptance.
Late harmful khong co late events la N/A, KHONG phai perfect0%.
Mean/SD va pointwise paired t intervals chi descriptive, small-n, conditional
on eval pool; chua multiple-comparison adjustment, chua example-level CI.
Khong gom MNLI views thanh them seeds. Partial groups khong du de ket luan GO.

Primary de xuat: final class NLL (lower), final Accuracy secondary. Harmful
chi la tan suat tang monitor NLL hon epsilon, khong phai hallucination hay
client fairness. Bao cao kem acceptance va quality de loai "reject all".
Dung final checkpoint, khong chon best held-out checkpoint/seed cho headline.

H1 chi duoc ho tro neu Core hon ordinary A/B control tren paired protocol
voi effect/uncertainty hop ly, khong chi hon raw khong co server labels.
Neu ngang/thua A/B hoac Diag, bao cao that va thu hep contribution.
So steps/data bang nhau van chua du claim compute superiority.
Muon H2 age-specific thi can delay evidence va thao luan participation confound.

## 8. Review logic va phan con mo

Da bo sung/kiem tra: eta khong double-scale, empty adapter hoc duoc,
model state/grad flags/modes duoc restore ca khi exception, microbatch weighting,
radius0=positive filter, constant radius, class-NLL local training, same query
count/no-op rejection, all4views/6seeds, reserved SST2 windows, overlap fail,
manifest tamper/duplicate seeds, skip/refuse overwrite va paired analyzer.
Integration dung Qwen/PEFT tiny that, khong mock core optimizer/forward.

CHUA dong: ket qua 1.5B controls, untouched-heldout historical audit, novelty
literature audit, GPU throughput/VRAM va convergence, FLOP/equal-walltime study,
example-level paired bootstrap/McNemar, fixed/random basis comparison,
nhieu clients/second backbone. Cac muc nay la limitation hoac experiment
tuy claim; khong duoc viet thanh finding da chung minh.
Khong co test unit nao bao dam paper acceptance hoac RIFT se thang.

## 9. Verification trong lan trien khai

- 125 tests PASS: causal study, core repair, scale objective, Week8 matrix,
  Core experiment matrices, paper-baseline integration, Week9 generation,
  persistent-factor baselines, theory contracts va notebook packaging. Khong
  can download/train full backbone.
- Real-data preflight: 36/36 cached GLUE task/seed cases pass voi v2
  normalized content-group policy; khong load/train model.
- Ruff F checks PASS tren 5 Python files moi; formatting da chay.
- Build tat ca phase/suite matrices thanh cong voi so job o bang tren.
- CLI freeze smoke QNLI, execute --dry-run: 6 PENDING, khong train.
- Analyzer tren root rong: 0/6 completed, 6 missing; khong tao metrics gia.
- Source archive smoke: kiem tra khop hash cua ca 80 Python files.
- Regression tim duoc va sua: timing field khong deterministic da bi chen
  vao legacy Week9 event comparison; hien timing chi bat trong causal study.
  Khong noi long assertion exact-training-equivalence de lam test pass.

Artifacts verification o `outputs/causal_review_20260928/`, KHONG phai
experimental results. Chua push GitHub hay launch GPU training dai.
