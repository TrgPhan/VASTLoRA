# RIFT method logic and language audit

Updated: 2026-09-30

## Ket luan

Khong phat hien bug logic trong duong chay RIFT classification da tao cohort
Week 8. Innovation, component scoring, positive anchor, full-core fitting,
Frobenius projection, candidate rank projection, min-risk gate va event metrics
khop voi nhau. Nhom 71 test muc tieu cho core, objective, gate, low-rank algebra,
theory counterexamples va matrix validation deu pass.

Paper truoc audit co mot so cau qua manh hoac thieu dieu kien. Cac cau do da
duoc sua trong `paper/rift_core_lncs`; chung khong phai loi cua result artifact.

## Audit tung khoi

### 1. Product innovation

- Code dung `gamma_l * (B_after A_after - B_dispatch A_dispatch)`, khong phai
  product khong scaling. Paper da them `gamma_l`.
- Day la factor-gauge invariant vi tung product `BA` khong doi duoi phep doi
  gauge kha nghich.
- Compact SVD duoc tinh tu low-rank factors, khong materialize dense update.
- Implementation bo singular value nho hon `1e-5` lan singular value lon nhat.
  Vi vay representation chi exact truoc numerical-rank truncation.
- Product innovation la gauge invariant, nhung SVD basis khong duy nhat khi co
  repeated singular values. Positive anchor co the phu thuoc numerical basis
  trong truong hop suy bien nay.

### 2. Component score va positive anchor

- Hook tinh `g_lj = -dL/dc` tai `c=0`, voi perturbation
  `c * s_lj * u_lj * v_lj^T`; `g_lj > 0` dung la favorable first-order sign.
- Anchor `diag((s/e) * 1[g>0])` khoi phuc dung positive-filter update sau khi
  nhan lai voi energy `e`.
- Positive filter chi la initialization. Full-core optimizer co the reintroduce
  coordinate co score am va mix voi coordinate khac trong cung incoming span.
  Khong duoc mo ta no la hard mask sau optimization.

### 3. Full-core fitting

- Hook cua core bieu dien dung `eta * e * U C V^T` theo row-vector convention.
- Proximal gradient khop voi `lambda/|A| * sum ||C-C0||_F^2`.
- Sau moi Adam step, moi layer duoc project ve Frobenius ball.
- RIFT-Diag dung cung examples, ba optimizer steps, candidate scales va gate,
  nhung chi co `r` bien moi layer; RIFT co `r^2`. Vi vay day la matched-data,
  matched-step ablation, khong phai equal-parameter hay equal-compute ablation.
- Ba Adam steps khong dam bao tim global optimum trong feasible ball.

### 4. Staleness radius

- `rho(tau) = rho0 / sqrt(1 + tau/tau0)` giam theo staleness.
- Absolute pre-projection displacement bound la `eta * e_l * rho(tau)`, khong
  chi la `rho(tau)`. Mot stale update co energy lon van co the co absolute
  allowance lon hon mot fresh update co energy nho.
- Do do paper chi duoc claim relative staleness-aware constraint, khong duoc
  claim absolute update magnitude luon giam theo staleness hay staleness safety.

### 5. Candidate gate

- Moi candidate duoc aggregate va rank-project truoc khi gate danh gia.
- Voi paired loss delta `d_j`, risk score la
  `mean(d) + 0.25 * sample_sd(d) / sqrt(n)`.
- Candidate feasible neu risk score `<= 0`; candidate feasible co risk nho nhat
  duoc chon; neu khong co candidate feasible thi reject.
- `0.25` la heuristic margin, khong phai 95% confidence coefficient.
- RIFT/RIFT-Diag branch override manifest defaults thanh `min_risk` va
  `freshness_fallback=False`. Frozen JSON van luu generic defaults; day la
  nominal config, khong phai effective branch behavior.
- Positive-filter comparator duoc enumerate truoc; exact risk tie giu comparator.
- Gate set bi query lap lai qua cac return, nen co the bi overfit va khong phai
  mot final held-out test set.

### 6. Rank va theoretical properties

- Trong fixed orthonormal `U,V`, `rank(U C V^T) <= r` va Frobenius core-to-model
  isometry la dung.
- Full-core feasible family chua diagonal family khi radius duong; strict
  inclusion can `r >= 2` va fixed basis.
- Bound chi ap dung cho repaired update truoc server rank projection. Truncated
  SVD projection khong globally non-expansive, nen khong duoc keo bound nay qua
  final rank projection ma khong them projection residual.
- Cac property tren khong chung minh convergence, lower test loss hoac safety.

### 7. Metrics

- Class-normalized NLL la cross-entropy sau khi softmax cac negative mean-token
  NLL cua candidate labels. No khong phai raw language-model token NLL.
- Harmful rate dung tat ca 32 measured returns lam denominator. Rejected return
  giu state khong doi va dong gop zero harm; metric khong conditional on accepted
  events.
- Late-harm denominator la tat ca measured returns co `tau >= 4`.
- Harm la monitor optimization diagnostic, khong lien quan toxicity, privacy
  hoac security.

### 8. Experimental execution

- Primary compact-state matrix dung cung freshness route cho tam warm-up returns;
  target method bat dau o measured phase.
- Client ranks `[2,4,8,4]` la active prefixes cua rank-8 PEFT adapter. Inactive
  gradients bi mask; `lora_alpha=8`, nen PEFT scaling co dinh bang 1.
- Core fit, gate va monitor co vai tro disjoint; final 1,024-example evaluation
  slice khong nam trong ba tap nay.
- 1.5B primary co 192 artifacts cung declared commit/matrix, nhung 80 artifacts
  ghi dirty worktree. RIFT-vs-RIFT-Diag tren MNLI-m, MNLI-mm va QNLI deu clean;
  SST-2 cua hai method nay dirty.
- No-repair dung commit sau nhung cung model/data revision, split, seed, schedule,
  budget, min-risk/no-fallback gate va rank projection. Source diff khong cho
  thay thay doi behavior tren exercised classification RIFT path. Co the dung
  nhu matched cross-commit radius-zero control, nhung same-commit rerun van co
  provenance manh hon.

## Claim duoc phep

- RIFT them full within-span interaction capacity so voi RIFT-Diag.
- Trong protocol da dong bang, RIFT thang RIFT-Diag tren ca sau seeds ve accuracy
  va class NLL cho hai MNLI evaluation views.
- RIFT co quality--update-harm trade-off; no khong uniformly safer.
- 3B transfer ung ho NLL tren QNLI va MNLI, khong ung ho universal accuracy
  dominance.

## Claim khong duoc phep

- RIFT giai quyet tong quat asynchronous FedLoRA.
- RIFT co formal convergence, robustness, privacy hoac safety guarantee.
- RIFT-Diag la equal-parameter/equal-compute ablation.
- SVD coordinates hoan toan gauge invariant trong degenerate subspace.
- Absolute correction size luon giam khi staleness tang.
- Gate margin `z=0.25` la 95% confidence bound.
- Adapted FedRot, online spectral va whole-update gate la full paper
  reproductions cua FedRot-LoRA, Spectral Surgery va AlignFed.

## Frozen-manifest caveat

`configs/rift_core_heldout_confirmation_matrix.json` co mot historical note goi
RIFT-Diag la `equal-budget` va generic gate fields hien
`largest_safe_scale/fallback=true`. Khong sua file nay sau khi co result vi se
lam thay matrix hash. Paper va canonical outline phai dung effective runner
behavior va caveat da audit o tren.
