# RIFT-Core: kich ban paper sau ba vong tu review

Ngay: 2026-09-27. Pham vi: manuscript va reanalysis, khong training moi.
Day la self-review cua coding assistant, KHONG phai peer review doc lap.
Khong cam ket acceptance; khong doi protocol/ket qua de tao ra chien thang.

Tai lieu nay la kich ban viet UU TIEN. [De cuong tong](rift_springer_paper_outline_vi.md)
giu baseline inventory va roadmap. Cac y tuong mo rong trong de cuong khong
duoc tu dong viet thanh contribution da duoc xac nhan.

Update 2026-09-28: [pre-Kaggle scientific/code review](rift_core_pre_kaggle_review_vi.md)
ghi blocker SST2 duplicate, 120 passing logic/theory tests va real-data35/36pass,
proof scope/counterexamples. Khong goi goi confirmation hien tai la ready.

## 1. Quyet dinh sau review

Chon mot method: **RIFT-Core**. Chon mot problem: **calibration-assisted
refinement of client updates in asynchronous federated LoRA classification**.

Async la setting cua evaluation. Hieu qua cua delay-dependent radius van
la gia thuyet chua duoc tach rieng, khong la headline da chung minh.
Heterogeneous ranks la mot dieu kien da thu, khong la claim da giai quyet
moi heterogeneity. Server co labeled task calibration data, khong phai
data-free FL. Phuong phap co server-side optimization, khong training-free.

Title de xuat:

**RIFT-Core: Calibration-Assisted Client-Update Refinement for
Asynchronous Federated LoRA**

Cau chuyen: client innovation chua huong cap nhat huu ich nhung khong nhat
thiet phai ap dung nguyen trang. Ta nghien cuu mot khong gian refinement
nho, nam trong hai spans cua innovation, va chon candidate bang calibration.
Day la hypothesis ve co che, khong mac dinh moi update stale deu sai.

Contribution duoc phep viet ngay:

1. Mo ta day du mot thiet ke update refinement: incoming SVD basis, full
   normalized core, trust constraint, candidate selection sau rank cap.
2. Chung minh tinh chat bieu dien va bound cuc bo don gian cua thiet ke.
   Day la mathematical characterization, khong mot global convergence theorem.
3. Bao cao retrospective empirical study tren 3 task families/4 eval views,
   bao gom so sanh full/diagonal va cac ket qua khong ung ho universal gains.

Chua viet "novel SVD/core", "first", "SOTA", "proven stale-update correction",
"guaranteed safety", "privacy-preserving", "stateless", "communication saving".
Loi ich nhan qua so voi ordinary server adaptation la contribution DU KIEN,
khong dien vao abstract nhu da co.

## 2. Evidence vua tinh lai, khong chi doc bang MD

Da parse 192 result.json: 4 views x 8 methods x 6 seeds 6101-6106.
Dung final_accuracy va final_class_nll, khong best checkpoint. Kiem tra
moi task/method co dung 6 seeds va khong trung identity task/method/seed.

[Audit JSON](rift_core_claim_evidence_audit.json) luu input paths, SHA256,
commit/dirty flag, metrics, pairwise differences va quy tac aggregation.
Nguon la outputs/rift_core_confirmation_v3_1_5b; khong bao gom corrected
extended baseline cohorts. Khong dung audit nay de chung nhan chung.

### Full core so voi diagonal-only

Delta = Core - Diag; accuracy dung percentage points, NLL dung raw units.
W/T/L la win/tie/loss tren TAT CA 6 seeds; khong bo seed thua.

| View | Delta accuracy (pp) | Acc W/T/L | Delta class NLL | NLL W/T/L |
|---|---:|---:|---:|---:|
| SST-2 | 0.000 | 2/1/3 | -0.002668 | 3/0/3 |
| QNLI | +0.163 | 4/0/2 | -0.004582 | 4/0/2 |
| MNLI-m | +1.449 | 6/0/0 | -0.030659 | 6/0/0 |
| MNLI-mm | +0.863 | 6/0/0 | -0.034076 | 6/0/0 |

Ket luan duoc phep: **evidence nhat quan nhat cho full-core so voi Diag nam
o MNLI trong cohort nay.** Khong suy ra significance hay population effect
chi tu win count. Hai MNLI views chung task/training mechanism, khong duoc
goi la 12 independent successful trials. Lua chon emphasis nay la retrospective;
giu ca SST-2/QNLI trong main results, khong xoa cac task it gain.

Core va Diag cung optimize tren server va dung cung gate route trong runner.
So sanh nay gan co che hon raw-vs-Core, nhung chua ket luan moi gain do
off-diagonal entries: can audit source/config equivalence va candidate choices.

### Quality khong dong nghia it harmful nhat

| View | Core acceptance (%) | Diag acceptance (%) | Core harmful (%) | Diag harmful (%) |
|---|---:|---:|---:|---:|
| SST-2 | 60.42 | 90.10 | 9.90 | 11.98 |
| QNLI | 58.33 | 75.00 | 12.50 | 11.98 |
| MNLI-m | 65.63 | 77.60 | 8.85 | 5.21 |
| MNLI-mm | 65.63 | 77.60 | 8.85 | 5.21 |

Core late harmful tren QNLI/MNLI cao hon Diag. Khong goi Core Pareto-dominant.
Acceptance/harmful la event metrics, khong phai privacy/toxicity metric.
Moi run chi co 7 late events: metric nay la secondary diagnostic con nhieu
bat dinh, khong du lam mot universal safety claim.

Artifact provenance: tat ca khai cung commit 5d34c8414b295d8a013658d8fd94355063033db9,
nhung 80/192 file co dirty=true. Ca Core/Diag SST-2 deu 6/6 dirty; Core/Diag
QNLI/MNLI deu clean theo metadata. Dirty khong chung minh ket qua sai;
commit ID khong chung minh source dong nhat. Can recover patch hoac rerun
targeted cells neu khong the reconstruct source. JSON hashes chi khoa file
ket qua dang co, khong chung nhan source, split independence hay correctness.

Dolly 7B: giu boundary observation da bao cao o
[Week 9 results](week9_7b_current_results_vi.md): Core ROUGE-L 0.334809,
online spectral 0.352167, raw 0.347247, n=2 cross-release. Core acceptance
27.15%, harmful 4.30%. Khong gop vao NLU means, khong goi la generalization win.

## 3. Audit logic quan trong hon cach dat ten

Nguon: [core_repair.py](../../src/riftlora/scale/core_repair.py),
[runner](../../scripts/run_kaggle_3b.py),
[matrix](../../configs/rift_core_heldout_confirmation_matrix.json).
Da doi chieu gate wiring voi runner tai commit cohort, khong chi HEAD.

1. Server nhan innovation D = client_after - dispatch_state, theo tung layer.
2. SVD D = U diag(s) V^T; e = ||s||_2; fit C trong e U C V^T.
3. Anchor C0 la diagonal s/e, chi giu components co score duong.
4. Optimize jointly layer cores bang calibration class NLL va proximal term,
   co per-layer radius rho(tau). Khong optimize U/V trong fitting nay.
5. Gate so sanh repaired candidates o cac scale 1, .5, .25 VOI positive-filter
   comparator scale 1. Moi candidate duoc aggregate va rank-project truoc eval.
6. Core/Diag ep min_risk va tat freshness fallback. Neu khong candidate hop le,
   giu state cu; exact tie uu tien comparator vi no duoc duyet truoc.

**Khong phai moi accepted return deu la Core repair.** Runtime route
rank_filtered trong Core branch la repaired route; spectral_comparator
la positive-score filter fallback, KHONG phai paper Spectral Surgery.

Mean repaired-route rates Core: SST-2 44.27%, QNLI 39.58%, MNLI 52.60%
tren measured returns. Cac rates do khong phai fraction accuracy gain do repair.
Muon quy ket contribution, can route ablation/counterfactual, khong chi count.

RIFT cu dung largest_safe_scale va co freshness fallback; gate-min-staleness
chi ap dung o legacy branch, khong duoc ap dung nham cho Core/Diag. Vi vay
legacy RIFT row KHONG la no-repair ablation sach.

Trong config, rift_gate_selection van hien largest_safe_scale, nhung Core
override trong runtime. Manuscript phai ghi EFFECTIVE behavior, khong chep
raw config field vao Algorithm 1. Prospective artifacts nen ghi effective
policy/candidate count de de reproduce; lan nay chua sua runner.

Gate risk score mean(delta_loss) + z * SE voi z=.25 la heuristic tren split
duoc tai su dung, khong mot 95% safety guarantee. Repeated adaptive queries,
candidate selection va shift toi test khong duoc bound boi ten "confidence".

Fit split va gate split disjoint chi giup han che fit leakage. Gate duoc dung
nhieu lan van co the bi overfit. Independent monitor/eval khong duoc tham gia
chon candidate, hyperparameter hay checkpoint.

## 4. Hai tinh chat co the chung minh, va gioi han cua chung

Day la tinh chat so cap de giai thich method, KHONG nhan nhu theorem moi cua FL.

### P1. Full core mo rong khong gian refinement

Cho U,V co r cot truc chuan, e>0, anchor C0 diagonal va rho>0.
Moi C diagonal thoa ||C-C0||_F <= rho cung la mot full matrix hop le.
Voi r>=2, C=C0+a E_ij, i!=j, 0<|a|<=rho, la full-core candidate khong
the viet bang diagonal core trong cung U/V. Tinh don anh follows from
U^T (U C V^T) V = C.

Vay feasible diagonal family la tap con that su cua full-core family.
Neu task loss differentiable, G_C la gradient tai C0, H=-offdiag(G_C):
directional derivative <G_C,H> = -||offdiag(G_C)||_F^2.
Khi offdiag(G_C) khac 0, du nho mot buoc theo H giam FIT loss bac nhat;
proximal penalty co dao ham bang 0 tai C0. Trust ball cho phep buoc du nho.

Dieu nay KHONG dam bao Adam 3 steps tim optimum, improve test accuracy,
hay loi ich con giu sau rank projection/gate. G_C co the khong co
off-diagonal signal; Diag co the tot hon khi full-core overfits.

### P2. Bound cho do lech quanh filtered anchor

Voi columns U,V truc chuan:

```text
||e U(C-C0)V^T||_F = e ||C-C0||_F <= e rho(tau)
rank(e U C V^T) <= r
```

Chung minh norm bang tinh truc chuan va cyclic trace; rank bang product bound.
Bound quanh filtered anchor, KHONG quanh original unfiltered innovation.
Voi server step eta, pre-projection perturbation bound nhan |eta|.
De bound final aggregate, phai cong them projection error, khong am tham
gia su truncated SVD la nonexpansive o moi diem.

Tat ca tinh chat chi mo ta expressivity/geometry, khong chung minh held-out
superiority, novelty, convergence, gauge invariance cua optimizer hay safety.

## 5. Claim ledger cho nguoi viet manuscript

| ID | Claim duoc viet | Muc bang chung | Khong duoc suy rong |
|---|---|---|---|
| C1 | Method fits a constrained core in each incoming innovation's two-sided span | Source + P1/P2 | Not first trainable core; not new global directions |
| C2 | Gate compares rank-projected repaired and filtered candidates | Current/cohort runner | Not all accepted updates are repaired; not true-risk guarantee |
| C3 | Full Core has higher endpoint accuracy and lower class NLL than Diag on all six paired seeds of each MNLI view in this cohort | Audit JSON | Not 12 independent replications, not preregistered significance |
| C4 | SST-2 mean accuracy ties; QNLI gains are small | Audit JSON | Not uniform dominance |
| C5 | Core has quality/acceptance/harm trade-offs | Endpoint metrics + Week9 boundary | Not safest, fastest or best generation model |
| H1 | Incoming-subspace refinement beats ordinary extra server fitting | Hypothesis, missing matched control | Do not state as result |
| H2 | Delay-dependent radius specifically solves staleness | Hypothesis, missing isolated delay study | Async setting is not causal evidence |
| H3 | Generalizes beyond current backbone/task setup | Not established | 7B Dolly does not demonstrate NLU scale transfer |

Related-work placement:
[LoRA-XS](https://arxiv.org/abs/2405.17604) learns a small matrix between
frozen SVD factors of pretrained weights. RIFT derives its basis from
incoming client innovation, then evaluates constrained candidates online.
[Spectral Surgery](https://arxiv.org/abs/2603.03995) reweights singular values
of a trained adapter post-hoc; full core can include off-diagonal terms.
[LoRA-FAIR](https://arxiv.org/abs/2411.14961) already studies server corrections
for federated LoRA aggregation/initialization. These distinctions describe
design, not proof that the combination is novel or valuable. Literature
overlap audit remains necessary before a methods-novelty submission.

### 5.1. Quy tac dat claim vao manuscript

Ap dung cho title, abstract, contributions, captions, Results va Conclusion,
khong chi rieng phan Limitations. Mot caveat o cuoi paper khong sua duoc
mot headline khang dinh qua muc o dau paper.

| Noi dung | Dat o dau | Quy tac viet |
|---|---|---|
| C1-C2: implemented mechanism | Method, Algorithm | Mo ta effective runtime, khong suy ra efficacy tu code |
| P1-P2: expressivity va perturbation bound | Method/Theoretical Properties | Ghi assumptions, pre-projection va filtered-anchor scope ngay canh proposition |
| C3-C5: endpoint observations | Results, limited Abstract/Conclusion | Ghi cohort, paired seeds, mixed/null findings; khong dung "significant" neu chua test |
| H1: hon ordinary server adaptation | Research Question + Limitations | Chua la finding; matched-control gap van mo doi voi causal methods claim |
| Loi ich rieng cua repair so voi gate/fallback | Ablation discussion + Limitations | Legacy RIFT khong la matched no-repair control; khong quy moi gain cho full core |
| H2: delay radius va staleness-specific benefit | Method cho formula; Discussion/Limitations cho effect | Async la setting; efficacy rieng chua established |
| Incoming basis tot hon fixed/random basis | Method choice + Limitations | Khong viet optimal basis hoac prove client subspace is superior |
| H3: backbone/task/client-scale generality | Setup + Limitations/Future Work | Ghi small simulated federation; khong suy rong generation/real deployment |
| Gate population safety | Method + Limitations | Empirical calibration criterion; khong confidence/safety guarantee |
| Full AlignFed/Spectral superiority | Setup, table labels/captions + Limitations | Ghi adaptation ngay tai comparison; khong chi chu thich o cuoi paper |
| Faster, communication saving, privacy, stateless, global convergence | Bo khoi contribution/claim | Khong liet ke moi muc nay nhu future promise; chi neu ro khi scope de bi hieu nham |
| Held-out independence va unreconstructable source | Evaluation protocol + artifact-status note | Pending integrity check, khong duoc coi la resolved limitation |
| Novelty sufficiency | Related Work + contribution wording | Cite precedent va phan biet co che; literature audit chua dong thi khong claim first/SOTA |

Khong chuyen ket qua bat loi hoac dieu kien data access vao appendix de
tranh nguoi doc thay. Labeled server-data access can noi tu Abstract/Setup;
generation boundary va quality/safety trade-off can nhac trong main text.
Future Work la ke hoach, khong evidence va khong loi hua ket qua se tot hon.

### 5.2. Limitations mau bang tieng Anh

Day la doan co the dua vao ban thao sau khi doi chieu lai final evidence.
No KHONG thay the integrity checklist o muc 5.3.

> **Server supervision and attribution.** RIFT-Core assumes access to labeled,
> task-relevant calibration data at the server and performs additional
> optimization and candidate evaluation. Our current comparisons do not
> establish that incoming-subspace refinement outperforms ordinary server-side
> adaptation under matched data and computational budgets. Improvements over
> aggregation-only controls therefore cannot be attributed exclusively to
> the core parameterization. The legacy filter-only variant also differs in
> candidate-selection policy and is not an isolated no-repair ablation.
>
> **Scope of the mechanism.** The geometric properties characterize the
> refinement family and its deviation from a filtered anchor before rank
> projection; they do not establish convergence, improved test risk, or
> optimality of the incoming basis. We have not isolated the contribution of
> the delay-dependent radius. Asynchrony is an evaluated setting rather than
> evidence that a specific staleness-correction mechanism has been validated.
>
> **Calibration and update stability.** Candidate acceptance is based on a
> repeatedly queried calibration set, not a population-level safety guarantee.
> Reported harmful-update rates measure monitor-loss increases, not content
> safety. The current classification runs contain only seven late events each,
> limiting the strength of late-update conclusions. Lower harmful rates must
> be interpreted alongside acceptance, endpoint quality, and computational
> cost. Full-core refinement does not uniformly improve all of these metrics.
>
> **External validity and comparisons.** The main classification evidence
> concerns one 1.5B backbone, three task families, and a small simulated
> federation. The two MNLI evaluation views are not independent training
> replications. Some comparison operators are adaptations to this simulator
> rather than full reproductions of their source papers. A separate two-seed
> 7B generation pilot shows that lower update harm can coexist with lower
> answer quality; it does not establish generalization of the classification
> gains. These results do not establish deployment-scale performance or
> computational and communication advantages.
>
> **Retrospective interpretation.** The method emphasis and interpretation
> were developed after inspecting existing results. We report these outcomes
> as retrospective observations rather than a preregistered confirmatory
> study. Win counts across seeds are descriptive and are not substitutes for
> uncertainty estimates or independent evaluation following model selection.

Khong viet "all splits were independent" hay "all runs are reproducible"
truoc khi audit xong. Neu final study bo sung controls/confirmation moi,
sua dung cac cau da duoc giai quyet va cite experiment/artifact cu the;
khong giu hoac xoa limitation mot cach may moc.

### 5.3. Cac dieu khong duoc giai quyet bang disclaimer

- **Data validity:** xac minh client/fit/gate/monitor/eval IDs va lich su
  selection. Neu test da duoc dung de tune, goi dung la exploratory va
  bo sung untouched evaluation neu muon independent confirmation.
- **Source provenance:** recover source/patch cua run dirty hoac rerun cell
  khong the xac minh. Chua xac minh thi khong dua cell do lam primary
  evidence; van giu audit record va khong loai theo ket qua thang/thua.
- **Algorithm fidelity:** khong dung ket qua implementation sai de claim
  thang paper baseline, ke ca co chu thich "approximate".
- **Central attribution:** muon ket luan repair co gia tri vuot extra server
  fitting thi can matched control; neu chua co chi giu descriptive claim.
- **Novelty:** related-work analysis phai du de bien luan contribution;
  mot cau "novelty is a limitation" khong thay cho viec doi chieu precedent.

Truoc submission, moi claim ket qua phai co experiment/proof reference.
Claim chua du evidence phai duoc ha thanh hypothesis, scoped observation,
limitation hoac bo khoi paper. Khong ket luan "submission ready" chi vi da
dien day du Limitations. Gate nay chua duoc danh dau complete.

## 6. Abstract mau: retrospective empirical draft

Doan duoi viet dung voi evidence hien tai, chua phai abstract camera-ready.
Giu limitations/provenance trong manuscript; khong bo caveats khi doi sang LaTeX.

> We study calibration-assisted refinement of client updates in asynchronous
> federated LoRA. RIFT-Core represents each incoming innovation in its
> two-sided singular-vector span and fits a small full core around a
> positive-component anchor. A delay-dependent trust constraint limits
> refinement, and a separate calibration gate selects among rank-projected
> repaired and filtered candidates or rejects the update. We characterize
> the representational inclusion of diagonal refinement within the full-core
> family and a pre-projection perturbation bound. A retrospective evaluation
> of Qwen2.5-1.5B on SST-2, QNLI, and the matched and mismatched MNLI views
> shows task-dependent benefits. Relative to diagonal refinement, the full
> core increases mean accuracy by 1.45 and 0.86 percentage points on the
> two MNLI views, with lower class NLL on all six paired seeds in each
> view. SST-2 mean accuracy is unchanged and QNLI gains are smaller.
> These quality gains do not imply uniformly lower harmful-update rates.
> A separate generation pilot also shows that lower update harm can
> coincide with lower answer quality and acceptance. The findings motivate
> constrained client-update refinement for classification, while leaving
> its advantage over equally budgeted server training and its specific
> benefit against staleness to further controlled evaluation.

Khong co thuong thuyet viet lai abstract de xoa H1/H2 missing evidence.
Neu venue khong chap nhan exploratory scope, can them evidence, khong chi
doi van phong. Chua chon venue thi chua ket luan abstract nay du tieu chuan.

## 7. Introduction va conclusion nen dan theo huong nao?

Introduction:
1. FL updates la candidate signals, khong phai directives bat buoc ap dung.
2. Scalar weighting/filtering han che flexibility; extra server data cho
   phep refinement nhung can cong khai chi phi va train-data assumption.
3. Ta kiem tra bounded full-core candidate family trong incoming span,
   khong tuyen bo da phat minh SVD hay eliminate staleness.
4. Preview gain o MNLI, task dependence va safety/progress trade-off.
5. Liet ke C1/P1-P2/C3-C5; khong liet ke H1-H3 nhu completed contributions.

Conclusion mau:

> RIFT-Core provides a constrained mechanism for refining client innovations
> before their incorporation into an asynchronous federated LoRA model.
> The observed classification results favor full-core over diagonal
> refinement most consistently on MNLI, but not uniformly across tasks or
> update-stability metrics. These observations support further evaluation
> of calibration-assisted update refinement rather than a general claim
> of staleness correction, computational efficiency, or generation gains.

Khi H1 control hoan thanh va ket qua ung ho, moi duoc them mot cau specific
ve matched control. Khong co placeholder fabricated numbers hay future
experiments viet bang thi qua khu.

## 8. Baseline presentation, khong lam dep bang cach loai doi thu

Ba nhom rieng: (A) adapted federated aggregation baselines, (B) server-assisted
mechanistic controls, (C) within-method ablations. Ghi server fit data/steps,
gate queries, trainable parameters va rank budget ngay canh comparison.

Nhom A: corrected FedAvg, FlexLoRA va FLoRG la main candidates sau provenance
audit; FFA/FLoRIST/FLoRA giu supplemental. Khong chep legacy rows.
Nhom B: raw/freshness, Whole-update calibration gate
(runtime alignfed_calibration), Online spectral reweighting
(runtime spectral_surgery), va matched server adaptation khi da co.
Nhom C: Core, Diag, no-repair cung policy, optional fixed/random basis.

Khong goi B la full AlignFed/Spectral Surgery. Full versions khac protocol
chua du evidence head-to-head; ghi related work va scope limitation.
FedEx incomplete: khong rank, van ghi incomplete status va ly do. Tat ca
valid seeds/task results duoc giu, khong select theo winner.

Muon claim incoming basis dac biet tot so voi core optimization noi chung,
them fixed/random-basis control cung dimension/data/budget; neu chua co,
chi mo ta basis choice, khong khang dinh no toi uu.

## 9. Ba vong review -> rewrite da thuc hien

| Vong | Draft bi phan bien | Evidence da kiem tra | Sua lai | Trang thai |
|---|---|---|---|---|
| 1: claim scope | "Core solves stale updates and improves safety broadly" | Week8/Week9 tables, P0 gaps | Async thanh setting; quality/stability trade-off, H2 chua verified | Overclaim removed, H2 unresolved |
| 2: method fidelity | "Gate applies repaired updates; Core gain isolates repair" | Core source, gate source, cohort git show | Viet repair/filter/reject selection; effective min_risk/fallback; same-gate control | Mechanism wording fixed, causal attribution unresolved |
| 3: empirical robustness | "Full core uniformly better, all results confirmatory" | Parse 192 JSON, pair six seeds, dirty flags | MNLI-specific consistency; show ties/losses/SST/QNLI; retrospective/provenance caveats | Numbers checked, independence/causality unresolved |

Final self-review:
- Descriptive claims C1-C5 co source/evidence va gioi han.
- P1/P2 dung trong assumptions, khong qua loi ly thuyet.
- Abstract/conclusion khong nhan H1-H3 nhu findings.
- Paper novelty/causal evidence/submission fit VAN con open.
- Dung loop o day vi van de con lai can data/experiments/source recovery,
  khong the giai quyet bang mot vong doi cau chu nua.

Day la danh gia cua cung mot assistant, khong gia lap nhieu reviewer doc lap,
khong phai vote accept va khong the thay the advisor/domain expert review.

## 10. Goi hoan thien toi thieu, khong mo rong scope vo han

| Can lam | Tai sao can | Dieu kien reuse / done |
|---|---|---|
| Source/split/selection audit | Protect result validity | Recover dirty patches; verify IDs/disjointness, history of tuning; rerun only unverifiable cells |
| Core/Diag/no-repair with identical gate/candidate policy | Isolate refinement from selection | Same score/anchor/splits/schedule; radius0 route checked; duplicate-candidate/query effects disclosed |
| Raw + server adaptation, plus server-only diagnostic | Test H1 and contribution of clients | Same objective, labeled data, exposure and candidate queries; record FLOPs/time, not steps only |
| Paired estimates and uncertainty | Quantify rather than count wins | All seeds; no task/view pseudoreplication; acknowledge retrospective selection |
| Clean frozen evaluation after dev decisions | Independent confirmation if needed | Fresh untouched evaluation pool when current scores guided tuning; new seeds alone insufficient |

Raw+server control phai dinh nghia ro ordinary adapter fitting tai server,
rank cap va gate policy; khong them incoming-core constraint roi goi la
independent comparator. Co the can two resource axes: same server-data
exposure and same measured compute, vi equal steps khong equal FLOPs.

Prioritize QNLI va MNLI cho diagnostic; primary table van giu tat ca ba
task families. Khong bo SST-2 chi vi gain nho/provenance kho.
Main comparison budget nho phai ghi few-update adaptation, khong convergence
benchmark. Khong can chay full GLUE hoac them 7B generation de "du so luong".

Delay factorial/no-delay-radius study bat buoc NEU nang H2 thanh contribution.
Second backbone, many clients, broad generation la extension theo claim/venue,
khong tuyen bo compulsory cho moi empirical paper. H1/control/provenance
van can cho mot submission phuong phap thuyet phuc trong narrow scope.

## 11. Ket luan readiness

**Ready to draft:** yes, nhu mot retrospective empirical manuscript co
method ro va claims C1-C5 gioi han. Khong can doi algorithm chi de doi story.

**Ready to claim a demonstrated novel async solution:** no, H1/H2 va overlap
audit chua dong. **Guaranteed acceptance:** khong the ket luan.

Neu controls moi ung ho: nang statement bang exact task/effect/uncertainty.
Neu ngang Diag/ordinary server fitting: giu findings nhu empirical/negative
result, xem lai method choice va venue; khong loai control de giu headline.
Khong doi sang "analysis paper" chi de tranh experiment validity requirements.

File nay va audit JSON la san pham vong review bang chung cu. Update 2026-09-28:
da trien khai opt-in controls va runner/analyzer trong
[causal experiment runbook](rift_core_causal_experiment_runbook_vi.md).
Default Core logic/config cu giu nguyen; code moi KHONG phai evidence moi.
Chua rerun full-model training, chua export final publication table cho
extended cohorts. H1/H2 va audit doc lap van chua duoc danh dau hoan thanh.

Verification cua lan review: PASS 192 input hashes va endpoint values,
32 aggregate rows, 16 paired comparisons, local links va Markdown whitespace.
Numerical sanity checks cho P1/P2 norm/rank/gradient identities cung PASS;
chung khong thay cho chung minh dai so va khong chung minh model performance.
