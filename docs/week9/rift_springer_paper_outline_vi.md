# RIFT-Core: de cuong paper hoi nghi va quyet dinh pham vi

> Historical roadmap. The canonical, evidence-updated manuscript blueprint is
> [docs/springer_outline.md](../springer_outline.md). Do not copy stale method
> equations, experiment status, or table plans from this file without checking
> the canonical blueprint.

Cap nhat: 2026-09-27.
Trang thai: chon method va thiet ke bang chung; CHUA xac nhan paper-ready.
Ban nay thay the de cuong Springer journal tong quat truoc do.
Khong thay doi algorithm, config frozen, ket qua hay notebook trong lan review nay.

Sau ba vong self-review, dung [kich ban claim-limited](rift_core_paper_narrative_vi.md)
lam ban viet uu tien va [audit 192 artifacts](rift_core_claim_evidence_audit.json)
lam evidence snapshot. De cuong nay giu roadmap; experiment du kien KHONG
dong nghia contribution da hoan thanh. Async la setting; specific staleness
correction van la hypothesis. Khong co self-review nao bao dam acceptance.

Khi viet manuscript, ap dung muc 5.1-5.3 cua kich ban claim-limited:
claim-placement matrix, Limitations mau va integrity gates. Cac dieu kien
ve server data, adapted baselines va scope cua proof phai xuat hien ngay
trong Setup/Method/caption lien quan, khong chi o Limitations cuoi paper.

## 1. Quyet dinh chinh

**Chon RIFT-Core lam phuong phap chinh.** Giu runtime ID `rift_core`.
RIFT-Diag la ablation diagonal-only. RIFT filter cu la tien than va doi chung
lich su, khong trinh bay ba bien the nhu ba dong gop chinh ngang hang.

Scope chinh: server-assisted asynchronous federated LoRA cho classification,
co labeled calibration data tai server, delayed client updates va rank budget.
Khong dinh vi thanh mot phuong phap FL khong can du lieu server.

Day la lua chon sau khi da xem ket qua. Khong viet rang da preregister Core
truoc cohort cu. Neu can claim confirmatory moi, khoa method va protocol
truoc luot danh gia tiep theo; khong doi method theo task/seed nao thang.

Ly do chon Core: evidence Week 8 ve accuracy/NLL va co che full-core ro hon
cho mot paper ve update repair. Day KHONG phai lua chon tot nhat neu thesis
duy nhat la harmful rate thap nhat: Diag tot hon Core tren nhieu safety slices.

Khong ai co the bao dam acceptance. Muc tieu la mot submission co cau hoi ro,
doi chung dung, bang chung nhan qua va gioi han trung thuc; venue cu the quyet
dinh tieu chuan novelty, do rong experiments va page limit.

## 2. Evidence nao thuc su ung ho lua chon nay?

Nguon: [Week 8 board](../week8/rift_core_final_results_board_vi.md),
cohort Qwen2.5-1.5B, 6 seeds 6101-6106, 1024 eval examples/view.

| Eval view | Core accuracy (%) | Diag accuracy (%) | Core class NLL | Diag class NLL |
|---|---:|---:|---:|---:|
| SST-2 | 92.285 | 92.285 | 0.202688 | 0.205356 |
| QNLI | 80.843 | 80.680 | 0.423123 | 0.427704 |
| MNLI-m | 82.210 | 80.762 | 0.459 | 0.489 |
| MNLI-mm | 81.901 | 81.038 | 0.452990 | 0.487065 |

Tinh tu raw JSON, Core hon Diag 1.449 pp tren MNLI-m va 0.863 pp tren MNLI-mm;
SST-2 hoa. Core hon Diag ca accuracy/NLL o 6/6 paired seeds tren moi MNLI
view; SST-2 accuracy W/T/L = 2/1/3, QNLI = 4/0/2.
Day la trung binh mo ta, chua phai ket luan significant tu paired test.
MNLI-m/mm la hai evaluation views cua cung task family, khong phai hai
bang chung doc lap ve learning dynamics.

Core KHONG thong tri safety: late harmful QNLI la 19.05% so voi 4.76% cua
Diag; MNLI-m/mm la 9.52% so voi 2.38%. Khong ghep accuracy cua Core voi
harmful cua Diag thanh mot hang ket qua "RIFT".

[Week 9 7B](week9_7b_current_results_vi.md) cho thay gioi han:
Core ROUGE-L 0.334809 so voi raw 0.347247 va online spectral 0.352167;
Core acceptance 27.15%, harmful 4.30%, runtime trung binh 388.8 phut.
Day la development evidence n=2, cross-release, khong phai held-out victory.
Giu ket qua nay trong limitations/supplement; khong xoa vi bat loi.
Khong so thoi gian cross-release nhu benchmark speed chuan.

## 3. Thesis va dong gop nen viet

Title de xuat:

**RIFT-Core: Calibration-Assisted Client-Update Refinement for Asynchronous
Federated LoRA**

Research question:

> What classification quality and update-stability trade-offs are observed
> when incoming client updates are refined through a constrained full core
> rather than diagonal-only adaptation in an asynchronous LoRA simulator?

Chon method description, elementary characterization va empirical evidence
lam ba phan cua paper, khong goi moi thanh phan la mot novelty doc lap:

1. **Update repair trong incoming innovation subspace.** Dung SVD cua
   client innovation tra ve, giu U/V va hoc core day du. Full core cho phep
   ket hop u_i v_j^T, khong chi doi singular values tren duong cheo.
2. **Rang buoc va kiem tra candidate thuc.** Khoang
   trust quanh positive-filter anchor hep lai khi stale; gate danh gia
   aggregate SAU rank projection tren split khac calibration fit. Day la
   implemented design, khong phai evidence hieu qua rieng cua delay radius.
   Co the chung minh representation inclusion va pre-projection norm bound.
3. **Retrospective empirical evidence.** Report all tasks/seeds, emphasize
   MNLI full/diag consistency cung null/mixed findings va chi phi. Causal
   evidence beyond extra server training van la viec CAN BO SUNG.

Tat ca claim hieu qua o tren la gia thuyet can kiem tra, khong phai ket luan
chi tu viec code co cac thanh phan do.

Khong nhan la moi: SVD, r x r trainable core, calibration gradient,
server-side optimization, hoac gan nhan "async" cho ky thuat co san.

- [LoRA-XS](https://arxiv.org/abs/2405.17604) da hoc ma tran nho giua
  frozen SVD factors cua pretrained weights. RIFT dung innovation moi
  tra ve lam basis; khac biet nay can ablation chung minh la co ich.
- [Spectral Surgery](https://arxiv.org/abs/2603.03995) da dung calibration
  gradients de reweight singular values cua trained adapter sau training.
  Core co off-diagonal mixing, online setting va constraint/gate; rieng
  viec dung gradient khong tao novelty.
- [LoRA-FAIR](https://arxiv.org/abs/2411.14961) da nghien cuu correction
  tai server cho aggregation bias va initialization lag. Can doi chieu
  objective/update equation, khong viet "server repair chua ai lam".
- [AlignFed](https://arxiv.org/html/2606.08197v1) la related work bat buoc
  cho async alignment. Implementation cua repo chua du de khang dinh
  vuot full AlignFed.

Day khong phai systematic novelty clearance. Truoc submission, cap nhat
literature va lap bang problem/objective/basis/data/budget/protocol doi voi
cac paper gan nhat, gom FedSteer/RAVAN neu claim canh tranh truc tiep voi chung.

Bo khoi headline: stateless, privacy guarantee, uplink compression,
global convergence, faster training, universal generation improvement,
"first", "SOTA" hoac thang moi competitor. Chua co bang chung du cho chung.

## 4. Baseline nao giu, doi ten, hay loai?

Dagger la chu thich, KHONG tu dong co nghia implementation sai.
Trong board hien tai, `[E-dagger]` cua FedEx chi 3/6 seeds moi task;
`[E-legacy]` cua FedAvg/FFA lai la implementation da bi thay the.
Phai doc y nghia tung nhan. Khong loai method vi ket qua no cao/thap.

| Runtime ID / artifact | Quyet dinh manuscript | Ly do va dieu kien |
|---|---|---|
| `fedavg_lora` corrected `persistent_factors_v2` | Giu baseline FL chinh | Dung snapshot factors that; goi async adaptation, khong full synchronous reproduction |
| `ffa_lora` corrected | Giu supplementary comparison | Frozen A/B-only la doi chung huu ich; khong dung hang legacy |
| `flexlora` [S] | Giu baseline rank-heterogeneous chinh | Operator paper trong async wrapper; cong khai mixing va rank budget |
| `florg` [S] corrected | Giu subspace/alignment baseline chinh | Da sua device bug, co 24/24 runs; audit param/init/rank extension truoc claim |
| `florist` [S] | Giu supplementary comparison | Cong khai energy threshold va rank cap; cap co the pha energy target |
| `flora_lora` | Giu appendix/product-control | Kiem tra co trung raw product update duoi protocol nay khong; khong dem hai lan |
| `raw`, `freshness` | Giu controls chinh | Khong sua va freshness-weighted async update; mo ta dung cong thuc |
| `alignfed_calibration` | GIU control, DOI TEN hien thi | "Whole-update calibration gate"; KHONG goi ket qua nay la AlignFed |
| `spectral_surgery` online | GIU adapted control | "Online spectral reweighting (adapted from Spectral Surgery)"; khong full paper |
| `alignfed_reference` | Chua dua vao bang ranking chung | Buffered/homogeneous protocol khac; semantic-map/pooling assumptions chua xac minh |
| `spectral_surgery_posthoc` | Related work/optional separate experiment | Edit cuoi, module/protocol khac; khong the thay hang online bang ten full |
| `fedex_lora` [E-dagger] | Loai khoi primary ranking hien tai | 12/24 runs, host-RAM failures; khong suy ra method kem chat luong |
| FedAvg/FFA [E-legacy] | Loai khoi evidence table manuscript | Algorithm fidelity da sua; giu archive, khong doi ten thanh corrected |
| `fedrot`, RAVAN va proxies khac | Appendix neu audit dat, con lai related work | Khong can dua het vao main; chua co audit nay xac nhan full paper fidelity |

Primary roster de xuat: frozen-base sanity reference, raw, freshness,
corrected async FedAvg-LoRA, FlexLoRA-async, FLoRG-async, whole-update gate,
online spectral reweighting, RIFT-Core. Frozen base bao cao rieng neu bang
qua rong. Diag/no-repair nam trong ablation table, khong coequal method claim.

Cac baseline hop le con lai da chay van duoc bao cao o appendix. Khong dung
viec rut gon de che ket qua trai claim. Literature table van giu paper gan
nhat du chua co valid quantitative reproduction.

**Adaptation co the la doi chung hop le** neu cong thuc dung, thay doi duoc
khai bao va comparison scope dung. Khong yeu cau benchmark y het paper goc.
Nhung khong the doi ten mot heuristic thanh full AlignFed/Spectral Surgery.

Khong co full AlignFed head-to-head => khong claim vuot async-FL SOTA.
Neu venue/claim can full competitor nay, can matched buffered experiment
cho ca RIFT va AlignFed, sau fidelity audit; khong chi them mot row khac env.
LoRA-FAIR can equation-level overlap audit; neu van de/objective gan den muc
claim hien tai khong tach duoc, day la baseline can them, khong tuy y bo.

Khong xoa code, raw results hay lich su bug. Chi thay danh muc manuscript.
Runtime IDs duoc giu nguyen de truy nguon; display label va fidelity note
di kem bang ket qua.

## 5. Cong thuc va logic can mo ta dung

Voi tung layer, D la innovation giua client_after va dispatch state:

```text
D = U diag(s) V^T
e = ||s||_2
C0 = diag((s / e) * 1[component_score > 0])
D_repaired = e U C V^T

rho(tau) = rho0 / sqrt(1 + tau / tau0)
min_C L_fit(W_server + eta * {e_l U_l C_l V_l^T}_l)
      + (lambda / number_of_active_layers) * sum_l ||C_l - C0_l||_F^2
subject to ||C_l - C0_l||_F <= rho(tau), for each active layer
```

Optimizer jointly fits layer cores; code default Adam 3 steps, LR .03,
rho0 .5, lambda .01, tau0 8. Paper phai lay tham so tu resolved run config,
khong tu defaults neu task overrides khac. e=0/empty rank duoc skip.

Candidate gate thu scales va danh gia aggregate da rank-project. Phai viet
ca policy chon candidate, query budget va reject/no-op, khong chi ghi "gate".
Core/Diag cung so sanh positive-filter comparator scale 1, ep min_risk va
tat freshness fallback trong runtime. Khong phai moi accepted candidate
deu la repaired core. Config field largest_safe_scale khong mo ta effective
Core behavior. Gate score z=.25 khong phai mot population safety guarantee.

Nguon implementation:
[core_repair.py](../../src/riftlora/scale/core_repair.py),
[runner](../../scripts/run_kaggle_3b.py),
[confirmation config](../../configs/rift_core_heldout_confirmation_matrix.json).

Ly thuyet vua du: neu U/V co cot truc chuan thi rank(U C V^T) <= r,
||e U(C-C0)V^T||_F = e||C-C0||_F <= e rho(tau).
Day la pre-projection bound quanh FILTERED anchor, khong phai bound quanh
original D, khong phai global convergence hay held-out safety theorem.
Bound cho aggregate sau truncation phai tinh them projection residual.
Khong claim Adam invariant voi moi rotation trong degenerate SVD subspace.
Core khong tao direction ngoai incoming left/right spans.

## 6. Nhung cho con thieu co the khien reviewer bac bo

### 6.1 Loi ich do repair hay hoc them o server?

Core/Diag duoc optimize tren labeled server data. Baseline FL khong co
buoc nay khong tu dong chung minh repair geometry tot hon.

Bat buoc them control "raw + server adaptation": cung fit split, objective,
so steps, gate split, candidate-query budget va rank cap. Ghi trainable
parameter count, tokens/forward/backward va runtime; cung so steps khong
dong nghia cung FLOPs. Them server-only de biet client updates co gia tri.
Cac paper baselines giu nguyen method, controls nay ghi la tu thiet ke.

Kiem tra local answer-token loss vs server class-normalized NLL: neu khac,
thu objective-matched control de tach loi ich doi loss khoi loi ich Core.
Khong am tham doi objective cua cohort da freeze.

### 6.2 Ablation hien tai bi confound

Runner ep Core/Diag sang `min_risk`; config legacy RIFT la
`largest_safe_scale`. Do do Core-vs-RIFT cu khong la "chi them core".

De ablate no-repair: cung Core route, cung scores/anchor/gate/scales,
radius=0, xac minh output trung anchor. Viec van chay optimizer o radius=0
co the phu hop compute-matched control nhung khong phai speed benchmark
cho filter-only. Full-vs-Diag can cung fitting va gating budget.

### 6.3 Async, data heterogeneity hay extra computation?

Current hard slice gop non-IID + high staleness + heterogeneous rank.
Can factorized study NEU muon claim giai quyet staleness hay robustness qua
regimes. Kich ban hep hien tai chi goi async la setting va cong khai chua
tach effect nay; khong mo ta hard-slice win nhu causal evidence.
No-delay-radius ablation phai giu cac thanh phan khac, khong tat luon gate.

### 6.4 Reliability, reuse va held-out exposure

- Moi run main co 7 late events; chua dat gate cu minimum 8. Ghi denominator,
  khong doi nguong sau khi thay ket qua de tuyen bo pass.
- Mot so cohort cu dirty; doi commit khong tu dong vo hieu so sanh.
  Chi reuse neu chung data IDs/split, model revision, schedule, objective,
  effective config va relevant source equivalence duoc audit.
- Neu khong reconstruct duoc source dirty da chay, rerun dung cells bi anh
  huong, khong mac dinh rerun moi thu.
- Audit lich su tune. Khong goi mot split la independent held-out neu da dung
  scores cua no de chon method/hyperparameters. Them seed moi tren cung split
  KHONG xoa duoc exposure. Can fresh untouched evaluation pool hoac cong khai
  current evidence la retrospective va bo sung confirmation moi.
- Khong bo seed xau; khong lay best test accuracy/NLL de chon checkpoint.
  Report endpoint frozen hoac checkpoint duoc chon bang development rule.
- Bon clients la small simulated federation; khong claim real deployment,
  scalability, secure aggregation hay end-to-end asynchronous throughput.

## 7. Goi thi nghiem toi thieu, theo thu tu uu tien

Khong mo rong tat ca datasets/models. Audit/reuse truoc, train sau.

| Uu tien | Experiment | Cau hoi | Trang thai |
|---|---|---|---|
| P0 | Audit artifacts + corrected baseline table | Evidence nao so sanh duoc? | Co reports, chua co unified manuscript manifest |
| P0 | Core/Diag/no-repair, gate-matched | Full core co gia tri rieng? | Co full/diag; legacy filter chua controlled |
| P0 | Raw+server adaptation, server-only, objective-matched | Co chi la them supervised fitting? | Can xac minh/chay matched controls |
| Conditional P0 | IID/non-IID x low/high delay tren QNLI va MNLI | Neu claim hieu qua rieng voi async/staleness | Hard slice da co; chua du de nang claim |
| P0 | Paired per-seed analysis, split/selection audit | Effect co on dinh va held-out that? | Means co san, chua du |
| P1 | Delay-independent radius, rank homogeneous/heterogeneous, calibration budget | Thanh phan nao quan trong? | Khoa grid nho tren dev truoc |
| P1 | Cung compute/time budget, memory va accept/progress curve | Core dang mua quality bang bao nhieu cost? | Runtime cu chua du |
| P1 | Mot backbone khac hoac 3B classification tren hai task | Effect vuot mot checkpoint? | 7B Dolly khong thay the experiment nay |
| P2 | Nhieu clients, broad generation, buffered head-to-head | Mo rong claim neu can | Khong bat buoc cho narrow prototype claim |

Bat dau controls tren QNLI va MNLI, noi cross-component benefit co the duoc
phan biet; sau do confirm main roster tren SST-2, QNLI va MNLI hai views.
Dung toan bo 6 paired seeds frozen cho primary comparison, khong chon theo
RIFT win. Chot statistical protocol truoc luot confirmation moi.

SST-2 la sanity task, QNLI/MNLI la evidence chinh. Khong can them RTE hay
toan bo GLUE chi de tang so cot. Dolly 7B la boundary experiment da co,
khong can ep no thanh evidence thanh cong. Neu claim "general FL for LLMs"
thi scope nay chua du va phai bo sung generation/broader architectures.

Thu nghiem radius0/no-delay co the can orchestration/config moi; tai lieu
nay la plan, KHONG tuyen bo da implement hoac da chay cac control con thieu.

## 8. Metrics va quy tac ket luan

Primary endpoint de xuat cho confirmation MOI: class-normalized NLL.
Accuracy la key secondary endpoint va guardrail cho quality.
Lua chon nay phai cong khai la prospective, khong gan lai cho cohort cu.

Bao cao paired differences Core-minus-baseline theo seed, mean/SD va
confidence interval voi phuong phap/assumptions ro rang; n=6 con it.
Neu test nhieu comparisons, khoa family va correction truoc; khong xem
1024 examples hoac 32 return events la 1024/32 independent training runs.

Safety la monitor-loss dynamics, KHONG phai toxicity:
harmful rate, late harmful rate, so event/late event, cumulative positive
loss increase, acceptance/no-op rate va final progress. Report independent
monitor split; khong dung gate split lam safety evaluation.

Them per-task paired plots va learning curves. MNLI hai views share trajectory
thi khong pool harmful nhu hai runs doc lap. Report accepted-event harmful
cung all-event harmful neu muon tach rejection khoi repair.

De goi "useful repair", can quality gain so voi matched server control,
khong doi bang acceptance gan 0 va cost khong cong khai. Khong yeu cau
thang moi metric moi task; chot trade-off/noninferiority margin theo nhu cau
trong dev, khong dat threshold vua khop ket qua da thay.

## 9. Outline hoi nghi Springer

Link Overleaf project rieng chua truy cap duoc, nen chua xac minh class cua no.
`sn-jnl` la journal template, khong mac dinh dung cho hoi nghi.
Neu venue dung LNCS, dung [template Springer Nature LNCS](https://www.overleaf.com/latex/templates/springer-lecture-notes-in-computer-science/kzwwpvhwnvfj)
voi `llncs`; venue instructions uu tien ve page limit, anonymity, references,
appendix, AI-use disclosures va camera-ready declarations.
Springer la publisher, khong phai mot hoi nghi hay mot muc acceptance chung.

| Section | Noi dung can viet | Bang chung can dien |
|---|---|---|
| 1. Introduction | Calibration-assisted update refinement; full/diag question; method, properties and empirical evidence | Khong mac dinh scalar/gate khong du; khong dump lich su VAST/MTiP |
| 2. Related Work and Problem Formulation | Async FL, rank aggregation, spectral editing/core parameterization; server-data assumption | Fidelity/assumption matrix; cite LoRA-XS, Spectral Surgery, AlignFed, LoRA-FAIR |
| 3. RIFT-Core | Innovation SVD, anchor, constrained core fit, gate sau rank projection; algorithm + small proposition | Cong thuc khop code, parameter/data/compute accounting |
| 4. Experimental Setup | Three task families/four views, client/rank/delay schedule, splits, budgets, baselines, frozen evaluation | Artifact manifest, baseline adaptation notes, metrics/CI |
| 5. Results and Analysis | Main classification, full/diag, matched controls khi co, cost/progress, known generation boundary | Tach existing evidence voi experiments chua chay; delay robustness chi khi co data |
| 6. Limitations and Conclusion | Calibration assumption, simulator, small client count, compute, generation trade-off, narrowed claim | Khong moi mot claim/experiment chua co |

Abstract viet sau cung: problem -> mechanism -> matched evidence -> limited
conclusion. Khong chen so lieu tot nhat tu cac bien the khac.

Main paper nen co 3 bang va 3 hinh: quality table, ablation table,
budget/fidelity table; method diagram, paired full/diag plot, quality-compute
curve. Safety chi tiet, all seeds, extra valid baselines, Dolly va proofs
dai dua appendix neu venue cho phep. Findings trai claim van nhac trong main,
khong chi chon dau ra co loi.

## 10. Checklist truoc submission

- [ ] Moi claim trong title/abstract/contributions/caption/conclusion co evidence reference hoac duoc ha muc/loai bo.
- [ ] H1-H3 chi duoc viet la hypothesis/limitation neu chua co experiment xac nhan.
- [ ] Adapted-baseline labels va server-data assumption xuat hien ngay tai comparison, khong bi giau trong appendix.
- [ ] Limitations duoc doi chieu voi evidence cuoi; khong dung disclaimer thay integrity/causal controls.
- [ ] Chon venue/track/page limit; lay dung template va anonymity policy.
- [x] Chon Core lam main, Diag/filter lam ablations trong de cuong.
- [x] Phan loai baseline va dat display label trung thuc trong de cuong.
- [ ] Doi chieu novelty gan nhat bang equations va official code neu co.
- [ ] Export bang chi gom results hop le, corrected factors, du paired seeds.
- [ ] Luu source/config/data/model/schedule hashes va selection history.
- [ ] Matched server-training va gate-policy controls hoan thanh.
- [ ] Paired uncertainty va matched controls hoan thanh.
- [ ] Neu claim delay-specific benefit: delay/IID controls hoan thanh.
- [ ] Audit independent held-out; freeze mot protocol moi neu can.
- [ ] Cost/progress trade-off va generation boundary duoc bao cao.
- [ ] Code artifact tai lap duoc; khong goi adapted baselines la full papers.

Ket luan: **Ready to draft mot retrospective empirical paper RIFT-Core;
CHUA xac nhan du evidence cho strong methods submission hay chac chan accept.**
Neu Core khong hon matched server-training/diagonal controls, ha claim ve
calibration-assisted adaptation study hoac chon method don gian hon cho
nghien cuu tiep theo; khong doi ten/bo control de giu novelty gia.

## 11. Nguon audit trong repo

- [Causal control runner va runbook](rift_core_causal_experiment_runbook_vi.md):
  code bo sung cho matched server fitting, same-gate ablation, delay/objective
  controls va paired reporting; chua co full-model results cho cac controls nay.
- [Research guide 12 weeks](../../RIFT_LoRA_Research_Guide_12_Weeks.md):
  historical safety-filter thesis; khong mac dinh dong nghia Core thesis.
- [Core research plan](../week8/rift_core_research_plan_vi.md).
- [Week 8 final board](../week8/rift_core_final_results_board_vi.md).
- [Corrected FedAvg/FFA fidelity](../week8/fedavg_ffa_fidelity_vi.md)
  va [corrected results](../week8/week8_factor_kaggle_recovery_results_vi.md).
- [Spectral FedLoRA fidelity](../week8/spectral_fedlora_fidelity_vi.md)
  va [72-run results](../week8/week8_spectral_fedlora_kaggle_results_vi.md).
- [AlignFed/Spectral audit](../week8/paper_baseline_implementation_audit_vi.md).
- [Week 9 7B results](week9_7b_current_results_vi.md).
