# RIFT-Core: review truoc dong goi Kaggle va submission

Ngay: 2026-09-28. Day la technical self-review, khong phai peer review doc lap.
KHONG train full backbone, khong sua runtime algorithm, khong chon lai seeds.
Ban v2 da bo sung content-group split policy, real-data preflight va notebook
Kaggle da dong goi; full backbone training van chua chay.

## 1. Verdict

**V2 READY ve mat code/preflight de launch co kiem soat.** Full backbone
confirmation van chua chay, va code/tiny-model pass khong tuong duong voi data
pipeline hay GPU environment da pass tren benchmark that.

**CHUA READY de khang dinh paper methods da du bang chung.** Khong ket luan
method sai hay NO-GO nghien cuu; can xu ly blocker va chay matched controls.
Chung minh tat ca cac properties dung van KHONG bao dam accept.

## 2. Findings theo muc do

### P1 (V1, da xu ly trong V2): SST-2 confirmation seed8202 tung dung vi duplicate train/eval

Nguon: [reserved windows](../../src/riftlora/scale/causal_study.py:34),
[content audit](../../src/riftlora/scale/causal_study.py:66),
[study spec](../../configs/rift_core_causal_study.json:10).

V1 da chay data-only qua CHINH run_experiment, stop truoc _load_model, tren cache
GLUE revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c. Khong tinh model score.
12 development task/seed cases pass; confirmation 23/24 pass.

Collision that:

```text
task: sst2, confirmation seed: 8202
train ID: train:66912, idx=66912, label=0
eval ID:  train:23736, idx=23736, label=0
sentence (ca hai): "ill-considered "
error: exact content overlap: train/evaluation
```

Loai source IDs cua eval khoi train chua loai cac rows khac co cung noi dung.
Audit dang hoat dong DUNG: dung truoc model loading. Trong attribution suite,
ca 6 variants cua SST2 seed8202 chia se data selection nay, khong chi Core.

V2 da sua theo dung policy: group theo normalized content tren eligible pool;
reserve ca dev/conf groups; loai tat ca train/calibration/monitor rows cung
group voi eval. Giu tat ca seeds, cung quy tac cho tat ca methods, va ghi audit
stats/content hashes. Real-data preflight sau sua pass 36/36. Kiem tra them
grouped/substring leakage cua SST2 va shared question/premise cua QNLI/MNLI
van la viec can can nhac truoc paper; exact equality khong bao phu het.

### P1: no-leakage trong run khong chung minh untouched held-out

[freeze](../../scripts/run_rift_causal_study.py:144) chi bat buoc audit note
khac rong, khong xac minh history. New seeds/offsets khong du neu eval pool
da duoc xem/tune. Can doi chieu history artifact; history khong recover duoc
thi ghi exploratory/repeated evaluation, hoac chon independent pool truoc
khi xem model scores. Khong dua van de nay vao Limitations roi goi confirmed.

### P1: server supervision lon hon client work, H1 van co the that bai

Default prospective study:

```text
client sample presentations = (8 warmup + 96 measured) * 1 step * 1 batch = 104
server-fit presentations <= 96 * 3 steps * 24 examples = 6912
score examples = 96 * 24 = 2304
gate example-evaluations = 96 * (1 current + 4 candidates) * 48 = 23040
```

Day la presentations, khong phai unique examples, FLOPs hay epochs. Empty
innovations co the khong fit Core, nen 6912 la upper bound. Candidate-scoring
class NLL con mo rong moi example thanh cac label continuations.

Nguon: [client settings](../../configs/local_1_5b_rift_development.json:43),
[calibration](../../configs/rift_core_heldout_confirmation_matrix.json:14),
[96 returns](../../configs/rift_core_causal_study.json:4).

Ko phai gian lan neu disclose va compare dung, nhung raw-vs-Core KHONG tach
duoc server supervision. Ordinary A/B + same gate, Diag, no-repair va
server-only la mandatory cho claim refinement. Neu server-only gan bang Core,
gia tri contribution tu clients yeu; neu A/B hon Core thi H1 khong duoc ung ho.
104 presentations tren pool512 chua phai hoi tu; can budget-sensitivity tren
DEV (vd local steps1/4/8), cung budget moi method, truoc claim robust training.
Khong bat buoc hoi tu cho few-update paper, nhung phai dat ten setting dung.

### P1: theory cu va Core manuscript co cac claim khac nhau

Guide12weeks line17 dung "gauge-invariant ... safety layer"; Section11 la
first-order signed FILTER argument. Core co full-matrix optimization va
rank projection. Khong duoc copy filter lemma thanh guarantee cho Core.
Tinh chat hinh hoc dung khong suy ra efficacy cua Adam/gate.
Xem proofs va counterexamples o muc4.

### P2: chua co du stress/analysis/release tools cho moi claim

| Phan | Hien co | Con thieu / tac dong |
|---|---|---|
| Mechanistic controls | Core, Diag, no-repair, A/B, server-only, raw | Chua co full-model results; LR choices can dev tuning cong bang |
| Delay | IID/latency factorial + constant radius | Doi speed doi participation; chua isolate age; khong claim causal correction |
| Objective | Shared client class-NLL suite | Chua co results; token-NLL vs class-NLL khong phai cung objective |
| Calibration | Disjoint gradient/gate/monitor | Chua co suite size/shift hay seed calibration tach khoi client seed |
| Incoming basis | P1/P2, Diag comparison | Chua co fixed/random basis; khong claim basis optimal |
| Uncertainty | Paired seed t intervals, all seeds | Chua hierarchical/example bootstrap, multiplicity policy; n=6 conditional on fixed eval |
| Costs | Fit time/steps/params/query counts | Khong FLOP/equal-walltime study; virtual schedule bo qua server processing delay |
| Provenance | Source zip/hash, pinned model/data | Audit note khong verify exposure; chi mot so dependency versions duoc log |
| Resume | Skip matched result; partial restart; locks | Partial restart la tu dau; can preserve outputs/locks/logs giua Kaggle sessions |
| Kaggle | Existing generic infrastructure | Moi controls chua full1.5B NF4 smoke tren T4; chua fresh-checkout release test |

Cac Python/config files moi con UNTRACKED trong local git o thoi diem review.
Khong the chung nhan notebook chi git-clone se co du release. Can commit/push
co scope, pin commit/release, va verify fresh checkout; lan review nay chua push.

## 3. Ket qua kiem tra

- 125 tests PASS: logic/integration/regression, theory contracts va notebook
  packaging. Qwen/PEFT integration dung tiny model.
- Data-only review: **36/36 task/seed cases pass** voi v2 content-group policy.
- V1 reproduce: SST2 seed8201 PASS, seed8202 FAIL; v2 giu seed8202 va xu ly
  overlap truoc selection, khong cherry-pick seed.
- Khong thay bang chung gradient/scale/restoration bug trong paths da test.
  Khong suy ra bug-free, chua benchmark GPU memory/performance.
- Tests khong chung minh mathematical theorem; proofs duoi day moi la ly le.

Files: [theory contracts](../../tests/test_rift_theory_contracts.py),
[real-data preflight](../../tests/test_rift_causal_data_preflight.py).

```powershell
$env:RIFT_REAL_DATA_PREFLIGHT = '1'
python -m pytest tests/test_rift_causal_data_preflight.py -q
Remove-Item Env:RIFT_REAL_DATA_PREFLIGHT
python -m pytest tests/test_rift_theory_contracts.py tests/test_rift_causal_study.py -q
```

Real-data test dung cache offline, KHONG download/load/train model. Khong
co cache thi fail vi dependency/data availability, khong silently pass.
Khong bat env flag thi 36 real-data cases SKIP, khong duoc bao la da validate.
Cache path vua kiem tra khop revision; offline fallback khong phai quyen doi
sang revision khac tren may Kaggle. Can assert pinned snapshot trong preflight.

## 4. Theory: cai nao dung, cai nao khong the suy ra

### P1: feasible family inclusion va local descent, DUNG voi assumptions

Gia su U,V co r cot orthonormal, e>0, anchor C0 diagonal, radius rho>0,
objective differentiable trong ideal real arithmetic, fixed basis/current model.

Moi diagonal C thoa ||C-C0||F<=rho thuoc full feasible ball. Voi r>=2,
C0+a*Eij (i!=j, 0<|a|<=rho) nam trong full ball nhung khong diagonal.
U^T(U C V^T)V=C nen hai C khac nhau tao update khac nhau.
Vay inclusion strict khi r>=2. Rank1 hoac rho0: khong co strict advantage.

Voi gradient GC tai C0, H=-offdiag(GC):

```text
<GC,H> = -||offdiag(GC)||F^2
```

Neu offdiag khac0, differentiability cho phep mot buoc du nho giam fit loss;
proximal term co derivative0 tai anchor. KHONG bao dam step .03, Adam3steps,
FP16 rounding, final rank-projected candidate, gate/test loss hay accuracy.
Feasible set lon hon chi dam bao optimum khong kem neu cung objective va
tim GLOBAL optimum. Khong bao dam training trajectory hay strict improvement.

### P2: norm/rank bounds, DUNG nhung rat hep

Dung orthonormality va cyclic trace:

```text
||e U(C-C0)V^T||F^2 = e^2 tr((C-C0)^T(C-C0))
                    = e^2 ||C-C0||F^2 <= e^2 rho^2
rank(e U C V^T) <= r
```

Rank r la retained INNOVATION rank, co the toi 2*client_rank truoc truncation,
khong phai mac dinh server rank/client rank. Bound quanh FILTERED anchor.
Voi gate scale a va eta server, pre-projection bound nhan |a*eta|.
Across layers, squared perturbations cong lai: eta^2*a^2*sum_l(e_l*rho_l)^2.

Dat A=S+eta*D, B=S+eta*D0, Pk la rank cap. Triangle inequality cho:

```text
||Pk(A)-Pk(B)||F <= ||A-B||F + ||Pk(A)-A||F + ||Pk(B)-B||F
```

Khong bo hai projection errors. Counterexample: A=diag(1.01,1),
B=diag(1,1.01), k=1. Input distance=sqrt(2)*.01, output distance=sqrt(2)*1.01:
amplification101. Hai top singular values deu unique. Global nonexpansiveness
KHONG dung, khong phai chi "chua tim duoc proof".

rho(age) giam khong suy ra absolute perturbation bound giam qua cac events,
vi e thay doi. e1=1,age0 cho bound.5; e2=100,age24 cho bound25.

### Filter lemma: DUNG o bac nhat, KHONG phai Core descent guarantee

Voi G tai current state, gain_j=-sigma_j*u_j^T G v_j, chi giu gain>0 thi
<G,Dfilter>=-sum(gain_kept)<0 neu co it nhat mot gain duong.
Neu fit objective L-smooth, mot scale alpha nho hon
2*sum(gain)/(L*||Dfilter||F^2) se giam fit loss truoc projection.
Code khong biet L va chi thu ladder huu han; Core con hoc off-diagonals.
Khong co theorem monotone descent/convergence cho actual async runner tu lemma nay.

### Gauge/SVD basis: can gioi han claim, khong goi invariant vo dieu kien

Phan biet: (a) LoRA factor gauge BQ,Q^-1A giu nguyen product; (b) lua chon
singular basis trong degenerate block. Product-space innovation tranh truc tiep
average factors, nhung khong tu dong lam tat ca filtering/optimizer invariant.

Counterexample: D=I2, G=diag(-2,1). SVD basis I cho gains(2,-1) va
filtered D0=diag(1,0). Cung D co basis xoay45do U=V=Q; gains(.5,.5), D0=I.
Hai valid SVD cho anchor khac nhau. Test theory da verify. Tren local backend,
compact_svd(I,I) va compact_svd(Q,Q^T) cung reproduce khac biet nay (floating
roundoff o repeated spectrum). Day la risk invariance/conditioning, khong
phai bang chung ket qua benchmark truoc do sai.

Co the claim product-space representation va scoped invariance khi spectrum
nondegenerate/consistent SVD convention; can proof rieng neu claim invariant
optimizer. Khong tu sua algorithm thanh degenerate-block method trong review.

### Gate safety, convergence va efficacy

- Mean gate deltas+z*SE<=0 voi z>=0 chi cho empirical mean delta<=0 tren
  gate duoc do; khong cho population guarantee, monitor safety hay test acc.
- Gate reuse adaptive nhieu lan: khong dung z=.25 nhu95% confidence guarantee.
- Fit loss (x-1)^2 giam tu x0 toi x.5 trong khi test loss (x+1)^2 tang.
  Counterexample nay du de bac universal fit-improvement => test-improvement.
- Async local training + finite Adam + projection + repeated gate + rejection
  chua co global convergence proof. Reject-all co the dung tien bo.
- H1(Core>A/B), H2(delay radius huu ich), H3(transfer) la empirical hypotheses,
  khong phai theorem co the ep thanh dung bang cach viet assumptions thuan loi.

## 5. Novelty va accept

Da mo lai primary sources, khong dua vao ten method:

- [LoRA-XS](https://arxiv.org/html/2405.17604v3): trainable small core giua
  frozen factors cua pretrained weights. Khong the claim trainable core la moi.
- [Spectral Surgery](https://arxiv.org/html/2603.03995v1): post-hoc spectrum
  editing cua trained adapter dung calibration sensitivities. RIFT-Core khac
  o incoming innovation, full mixing va online gate, nhung khac thiet ke chua
  du chung minh novelty/value. Paper nay cung co random-edit va calibration
  budget ablations; day la ly do khoa hoc de can signal-vs-regularization control.
- [LoRA-FAIR](https://arxiv.org/abs/2411.14961): da co server correction cho
  federated LoRA. Khong claim server correction noi chung la moi. Phan biet
  aggregation/initialization refinement voi labeled calibration core fitting.

Day la targeted overlap check, KHONG phai exhaustive literature certificate.
Novelty co the nam o cach refine innovation va bang chung khi nao full mixing
co ich trong async FL, khong nam o SVD/Adam/rxr core rieng le. Neu loi ich chi
la hoc them supervised server data, contribution methods se yeu.

[NeurIPS reviewer guidelines](https://neurips.cc/Conferences/2025/ReviewerGuidelines)
tach quality, clarity, significance va originality; combination existing
ideas co the co originality neu co insight/motivation thuyet phuc. Day la
tham chieu reviewer, KHONG phai tieu chuan cua mot hoi nghi Springer cu the.
[Checklist](https://nips.cc/public/guides/PaperChecklist) yeu cau assumptions,
proofs, reproducibility va giai thich uncertainty cho claims lien quan.

Nhan dinh cua review nay:
- P1/P2 la elementary characterization, khong du lam theory contribution chinh.
- Mot empirical methods paper van hop le khi khong co global convergence
  theorem, neu claims hep va evidence du manh. Khong can co theorem cho moi metric.
- Prove P1/P2 + matched gains + credible novelty + robust protocol + venue fit
  se tang tinh thuyet phuc, KHONG tao guarantee accept hay mot xac suat da biet.
- Hien tai toi chua khuyen nop nhu mot strong methods paper. Sau khi controls
  ung ho, co the danh gia lai; neu khong ung ho thi thu hep/doi contribution,
  khong giau ket qua. Limitations khong chua duoc central claim sai/leakage.
- Springer la publisher/template family; can ten conference/track de danh
  gia nguong significance, page limit va loai contribution phu hop.

## 6. Gate truoc notebook va truoc submission

Truoc dong goi confirmation:
1. Da xu ly duplicate theo content-group rule chung, rerun36data-only cases,
   giu8202; can lap lai preflight tren environment Kaggle truoc full training.
2. Audit source/split history va chot evaluation terminology/primary comparisons.
3. Freeze DEV tuning protocol, data-access assumptions va compute accounting.
4. Commit/release nguon can thiet, fresh-checkout import/tests + pinned dependencies.
5. Kaggle T4 NF4 full-model smoke moi variant; check VRAM, finite gradients,
   du result/CSV, skip/import/restart. Khong train144jobs truoc smoke.

Truoc methods submission:
1. Du all-seed Core/Diag/no-repair/A-B/server-only/raw results tren protocol hop le.
2. Dev calibration size/shift va client-budget sensitivity; predeclare final setting.
3. Paired evidence + multiple-comparison policy, all outcomes, fair cost table.
4. Delay/rank/basis/scale controls chi bat buoc theo headline claims tuong ung.
5. Manuscript equations/Algorithm khop runtime; scope proofs nhu muc4;
   novelty table va baseline fidelity duoc doi chieu theo primary sources.

KHONG can prove "method khong co van de gi" (mot universal claim khong the
kiem chung bang finite tests). Can show contracts dung, boundary ro, va
empirical advantage co y nghia trong setting cong khai.
