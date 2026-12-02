# RIFT: review roadmap 12 tuan va muc do san sang viet paper

Ngay review: 2026-09-12.

Day la de xuat, khong phai protocol da freeze. Khong thay doi method, config,
ket qua cu hay chay them training trong lan review nay. Cac so lieu ben duoi
duoc doi chieu voi final results board; khong phai mot lan tai chay toan bo.

## 1. Ket luan

**GO de tiep tuc do an; chua du bang chung de ket luan paper-ready.**
Roadmap da co skeleton tot: innovation chinh xac, low-rank implementation,
calibration tach role, baselines, classification, generation, ablations va scale.
Thieu lon nhat khong phai so dataset, ma la doi chung de quy loi ich cho dung
co che RIFT thay vi cho viec hoc them tren du lieu server.

Kha nang duoc chap nhan paper va dat do an con phu thuoc venue, rubric va GVHD.
Khong co moc accuracy, so model hay so seed nao tu dong bao dam hai ket qua nay.

## 2. Nhung diem can sua trong plan

| Uu tien | Van de | Bang chung / viec can lam |
| --- | --- | --- |
| P1 | Claim va method khong con trung nhau | Guide section 1, 19 van tap trung positive-component safety filter; ket qua manh Week 8 la Core co toi uu server. Dinh nghia rieng RIFT-filter, Diag, Core va chon mot primary method truoc confirmation moi. |
| P1 | Chua tach tac dung server learning | Core dung 3 optimization steps tren 24 calibration examples moi return; client local budget rat nho. Can equal-server-budget controls, khong chi equal client returns. |
| P1 | Chua co bang chung tach rieng async | Matrix confirmation hien tai gom non-IID, high delay, heterogeneous rank vao mot regime, 4 clients. Can tach nhung yeu to nay. |
| P1 | Safety claim rong hon ket qua | QNLI late harmful: Core 19.05%, Align-calibration 11.90%, Diag 4.76%. Core tot quality nhung khong safest tren moi task. |
| P1 | Confirmation chua dong nghia ket luan cuoi | Board ghi mot so run local dirty, 7 late events/run trong khi gate can 8. Kiem tra provenance va mo rong late-event coverage bang protocol moi; khong ha gate de pass ket qua cu. |
| P2 | Threshold trong guide va config khac nhau | Guide late >= 8; confirmation late_tau=4, extreme_tau=8. Guide z=0/min-mean gate; config z=.25/largest-safe-scale. Can version hoa, khong doi ten metric cua run cu. |
| P2 | Week 9 exit criterion chua chung minh retention | Train adapter generation rieng khong chung minh classification adapter khong quen nang luc sinh. Can cross-task evaluation tren chinh checkpoint classification, hoac bo retention claim. |
| P2 | Week 10-12 qua gon | Can danh sach doi chung, paired CI, compute accounting, manuscript, release va reproduction checklist cu the. Bat dau viet Method/Setup ngay, khong doi het thuc nghiem. |

Nguon noi bo: [guide](../../RIFT_LoRA_Research_Guide_12_Weeks.md),
[confirmation matrix](../../configs/rift_core_heldout_confirmation_matrix.json),
[final board](../week8/rift_core_final_results_board_vi.md),
[Core plan](../week8/rift_core_research_plan_vi.md),
[Core implementation](../../src/riftlora/scale/core_repair.py).

Luu y: cac bug da danh dau fixed trong fairness review cu khong duoc tinh la
bug hien tai. Lan nay la review research-readiness, khong phai audit tung dong code.

## 3. Claim nen theo duoi

De xuat claim de kiem chung, chua phai ket luan:

> Constrained server-side repair within the intrinsic subspaces of delayed
> LoRA innovations can improve the quality-safety-compute tradeoff under
> asynchronous, heterogeneous-rank federated adaptation.

Can tra loi ba cau hoi:

1. Repair co hon whole-update gate va diagonal repair khi cung du lieu/compute?
2. Co che delay-aware co gia tri them khi delay tang, hay chi la server fine-tuning?
3. Loi ich co con khi calibration nho/lech va khi tang client/model size?

Neu Core khong hon Diag du de bu chi phi: chon Diag lam main method, Core la ablation.
Neu loi ich hoan toan do hoc server: thu hep claim thanh calibration-assisted
adaptation; khong goi do la dot pha xu ly staleness. Khong chon method/seed rieng
cho tung held-out task sau khi nhin ket qua roi bao cao nhu mot method duy nhat.

## 4. Novelty va phan ly thuyet

SVD + gradient-guided singular reweighting da co trong
[Spectral Surgery](https://arxiv.org/abs/2603.03995).
Trainable small core giua hai frozen SVD factors da co trong
[LoRA-XS](https://arxiv.org/abs/2405.17604).
Calibration-based cross-version alignment va freshness/participation weighting
da co trong [AlignFed](https://arxiv.org/abs/2606.08197).
Vi vay khong dung tung thanh phan nay lam claim "lan dau".

Phan co the phat trien la repair **innovation tu dispatch den return**, trust
constraint phu thuoc delay, va selection tren update sau server-rank projection.
Day la huong novelty can kiem chung; review nay khong chung minh chua ai lam.
Can literature matrix ghi ro input object, trainable variables, data server,
delay handling, rank projection, compute va code fidelity cua moi paper gan nhat.

Ly thuyet toi thieu:

- Dinh nghia objective population va calibration surrogate; client-weighted hay
  example-weighted phai ro, nhat la khi client sizes/arrival frequencies khac nhau.
- Chung minh innovation va compact factor algebra; test factor reparameterization.
- First-order descent chi la local surrogate property. Voi L-smooth loss,
  loss change bi chan boi inner product cong L/2 nhan squared update norm.
  Can tinh gradient estimation error va residual do rank projection neu mo rong bound.
- Gate tren calibration khong bao dam test loss giam; z=.25 khong phai 95% guarantee.
- Full Core dung Adam trong SVD coordinates: khong tu dong ke thua invariance
  voi rotation trong degenerate singular subspaces. Test repeated singular values
  va gioi han claim neu chua co proof cho optimizer/operator hoan chinh.
- Khong hua convergence theorem cho toan bo heuristic. Mot proposition dung,
  assumptions ro va co che duoc ablation tot gia tri hon proof qua tam.

## 5. Baselines va ablations bat buoc

| Doi chung | Cau hoi no tra loi |
| --- | --- |
| Frozen base; raw/exact; freshness | Model da biet gi? FL va staleness weighting dong gop bao nhieu? |
| Whole-update calibration gate | Chi reject/scale ca update da du chua? |
| Spectral online adaptation | Can hoc full core hay chi singular reweighting? Ghi ro day la adaptation. |
| Spectral post-hoc paper protocol | Refinement cuoi training co dat cung loi ich? Bao cao rieng protocol/timing. |
| RIFT-filter; Diag; Core | Tach filtering, diagonal optimization va off-diagonal mixing. |
| Raw + server LoRA fine-tuning cung budget | Loi ich Core co chi do du lieu/hoc them o server? |
| Server-only LoRA tren cung calibration | Client updates co them gia tri so voi chi hoc server? |
| Core khong delay dependence; khong repair; khong gate | Thanh phan nao thuc su can thiet? |

Ngoai ra co the them Spectral + matched server optimization de thach thuc truc
tiep co che repair. Budget phai tinh forward/backward, token exposures, gate
queries va wall time, khong chi dem parameters hay optimizer steps.
Noi ro 24 unique examples lap lai 3 lan khong phai 72 independent examples.

AlignFed full can grouping + semantic alignment + participation weighting;
khong doi ten whole-update gate thanh full AlignFed. So sanh full framework
trong cohort protocol tuong thich, kem buffered base/control va RIFT counterpart.
Neu chua co RIFT model runner buffered tuong ung, danh dau chua hoan tat so sanh,
khong ghep immediate va buffered thanh bang ket luan algorithm cong bang.

Khong bat buoc port tat ca paper da doc. Uu tien doi thu gan co che va dung
problem; baseline it nhung faithful/equal-budget tot hon nhieu baseline yeu.
Cho moi baseline cung dev search budget; khong lam baseline yeu de RIFT thang.

## 6. Thiet ke thuc nghiem con thieu

**Mechanism study:** 2 x 2 x 2: IID/non-IID, low/high staleness,
homogeneous/heterogeneous rank. Dung model nho va mot task de sang loc, sau do
confirm cac interaction quan trong tren 1.5B. Them synchronous/no-delay control.
Random latency khong rang buoc cung rank/label; giu paired schedule giua methods.

**Scale clients:** 4 clients giu lam debug; de xuat 10 va 20 clients cho stress.
Do coverage, arrival imbalance, slow-client/rare-label quality. Neu claim huong
den edge deployment, them jitter va partial participation. Khong can chay moi
to hop cua tat ca dimensions tren moi dataset.

**Calibration:** sweep 24/96/256 examples voi role tach biet; balanced, skewed,
va domain-shifted pool. Kiem tra calibration gate reuse/adaptive selection.
Monitor khong duoc tham gia accept/reject; final eval khong dung tune.

**Learning budget:** chay fixed-budget learning curves, vi du 64/256/512 returns
da duoc chuan bi cho Week 9. Chon budget tren dev va theo doan cuoi learning curve,
khong dung final held-out de chon stopping point. Khong can moi method cung so
epoch den "hoi tu"; can cong bo ca matched client work va matched total compute.

**Late harm:** 7 late returns/seed qua it de ket luan manh. Muc lap ke hoach
co the la 20-30 late returns/run, sau do kiem tra do rong CI; day khong phai
nguong thong ke bao dam. Bao cao count, rate, cumulative positive NLL increases,
acceptance va utility cung nhau. Reject tat ca khong duoc coi la thanh cong.

**Causal diagnostic:** tren cung server state va cung returned innovation,
thu raw/filter/repair de do immediate intervention effect. Tach bang nay khoi
end-to-end trajectories vi cac methods se tao server states/client updates khac nhau.

**Statistics:** 6 seeds paired cho main confirmation, 10 neu ngan sach cho phep;
bao cao tat ca seed va CI cua paired differences. Khong coi moi update la mot
independent replicate. MNLI-m/mm la hai evaluation views, khong phai hai train
tasks doc lap. Best checkpoint phai chon tren dev; max test accuracy/min test
NLL qua nhieu checkpoints chi la descriptive, khong phai confirmation score.

## 7. Dataset: them it nhung dung muc dich

| Dataset / view | Vai tro | Metrics va split |
| --- | --- | --- |
| SST-2 | Cheap regression/sanity control | Accuracy, class NLL; ghi ro 1024 cau hien tai la custom train-heldout, khong phai official validation score. |
| QNLI | Quality-safety conflict; task quan trong de phan bac claim | Accuracy/NLL, late harm, tail-client quality. |
| MNLI-m va MNLI-mm | NLI va matched/mismatched transfer | Mot training trajectory, hai eval views; NLL/accuracy theo genre neu co. |
| Dolly QA | Giu generation diagnostic va budget study hien co | Response NLL, ROUGE-L F1/P/R, output length, truncation, human correctness audit. |
| SQuAD 1.1 (uu tien them) | Grounded QA, bot phu thuoc factual recall va do dai van phong | Official-normalized EM/token F1, response NLL; multi-reference scoring; article/context-disjoint roles. |

[SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) co cau tra loi nam trong
passage. De xuat nay nham lam metric de dien giai hon, khong dam bao RIFT thang.
Chua can SQuAD 2.0 vi no them bai toan abstention. Khong can them Alpaca/GSM8K
chi de tang so benchmark; chi them neu claim can instruction/reasoning generality.

Eval size de xuat: dev 256-512 de screen; confirmation 1024-2048 tren QNLI/MNLI,
SQuAD pilot 256 roi confirm 1024-2048 neu ngan sach cho phep. SST-2 dung split
san co va ten dung, khong tao them mau doc lap bang duplication. Tang eval giam
nhieu do tap cau, khong giai quyet variation giua training seeds.

Can them **data provenance**, khong chi them so cau: source revision/license,
IDs, content hashes, near-duplicate/context checks, label/client distribution,
token-length/truncation histograms va sample exclusions. Cac held-out da xem
roi dung de thay doi method phai duoc danh dau exploratory; confirmation moi
can pool/seed/protocol chua dung tune. Model pretraining contamination van la
limitation; disjoint local IDs khong loai tru duoc no.

## 8. Model va tai nguyen

| Tier | De xuat | Muc dich |
| --- | --- | --- |
| Debug | Tiny model da co | Algebra, RNG, leakage, invariant tests va factorial cheap. Khong thay bang chung LLM. |
| Main | Qwen2.5-1.5B-Instruct | Hoan tat controls va confirmation tren budget co the lap lai. |
| Scale | Qwen2.5-3B-Instruct | Cung family, 2 task dai dien + methods quan trong; khong can nhan toan bo matrix. |
| Optional generality | Llama-3.2-3B-Instruct | Family thu hai tren 1-2 tasks neu con ngan sach va du dieu kien truy cap model. |
| Stretch | 7B | Chi sau khi controls/claim da vung; khong phai dieu kien bat buoc de co do an/paper. |

Model cards: [Qwen 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct),
[Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct).
T4 x2 khong tu dong thanh mot GPU 32GB: hai job mot GPU/job va model sharding
la hai cach khac nhau. Memory phu thuoc sequence, activations, optimizer va
calibration hooks; phai smoke test, khong cam ket fit chi dua parameter count.
Dung chung quantization/dtype trong moi paired cohort; them nho BF16/NF4 check
neu muon tach quantization artifact, khong doi precision rieng cho method yeu.

## 9. Metrics va dieu kien ket luan

Primary claim khong nen la "acc cao nhat tren tat ca". Chon truoc:

- Quality: paired accuracy/EM/F1 difference va NLL; learning-curve AUC.
- Safety: late harmful rate/count, cumulative late harm, worst step, acceptance.
- Cost: server F/B/token exposures, seconds/return, time-to-target, peak memory.
- Fairness: slow-client/rare-domain quality va update contribution/coverage.

De ket luan repair co gia tri: quality gain so voi baseline manh cung budget,
safety trong margin da chon tren dev, va chi phi chap nhan duoc. Neu chon
claim safety-first thi phai chung minh safety gain va quality non-inferiority;
khong doi primary claim sau khi xem confirmation de luon pass.

Harmful o day la **monitor loss tang sau update**, khong phai toxic content.
Virtual arrival time khong dong nghia real runtime; muon claim throughput can
tinh server processing/network vao timing, hoac gioi han claim la simulator.
Server-side filtering sau upload khong tu dong tiet kiem uplink. Khong claim
stateless/DP/privacy guarantee neu chua dinh nghia state va co proof tuong ung.

## 10. Dieu chinh Week 9-12 va deliverables

| Phase | Cong viec | Exit artifact |
| --- | --- | --- |
| Week 9 | Hoan tat development budget/concise study; chon objective, prompt, budget; them grounded QA neu kip; viet Method/Setup draft | Frozen development decision log; manifest moi; khong ghep ket qua khac pool/prompt |
| Week 10 | Matched-server-budget controls; Core-vs-Diag; factorial delay/rank/data; calibration shift; cost profiling | Ablation tables va quality-safety-cost curves, gom ca negative results |
| Week 11 | Clean confirmation main model; selected 3B transfer; optional family thu hai | Immutable code/config/data manifests, paired CI, traceable results |
| Week 12 | Final analysis, paper/thesis writing, reproduction va demo | Manuscript, appendix, artifact release, huong dan 1 lenh, slides/demo |

Khong doi den Week 12 moi viet. Bat dau ngay voi: problem/assumptions, related
work matrix, pseudocode, math va experiment protocol. De Result/Discussion cap
nhat theo bang chung. Can them BibTeX, figure scripts, dependency lock/model
revision, run ledger completed/failed/OOM, compute budget va limitations.
Kiem tra mot clean-environment reproduction tren run nho; adapter checkpoint
chi evaluation khong duoc quang cao nhu exact training resume.

Hien Week 9 co learning-curve/checkpoint tooling va runbook, nhung do khong phai
bang chung hoi tu. Cohort Dolly cu moi partial 22/84 va chua co RIFT results;
khong dung no de ket luan RIFT thang generation. Prompt/common-eligibility pool
moi phai thanh cohort moi, khong reuse so lieu cu khac protocol.

**Thu tu dau tu tiep theo:** equal-budget controls -> delay/rank mechanism ->
calibration robustness -> clean confirmation -> 3B -> optional extra family.
Them SQuAD la huu ich; scale 7B hay them nhieu dataset truoc cac buoc tren
khong giai quyet lo hong attribution/novelty.
