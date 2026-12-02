# Review scope 12 tuan: Dolly, RTE va GLUE

Ngay review: 2026-09-14. Day la de xuat uu tien sau khi doc lai guide, code,
Week 8 final board, hai cohort Dolly va nguon paper. Khong doi protocol da
freeze, khong sua method hay chay training trong lan review nay.

## 1. Ket luan va thesis can giu

Khong bat buoc phai chay Dolly, RTE hay toan bo GLUE de chung minh mot dong gop
hep ve asynchronous FedLoRA. Can chon experiment theo cau hoi khoa hoc, thay
vi hoan thanh moi dataset co trong literature list. Viec paper duoc chap nhan
con phu thuoc dong gop, bang chung va venue; khong co so benchmark bao dam GO.

Guide hien dinh nghia RIFT la rank-wise safety filter cho stale innovations.
Ket qua Core lai co them server optimization trong intrinsic subspaces. Can
cap nhat Method va hypothesis de phan biet filter, diagonal repair va full-core
repair; khong lay core accuracy gains lam bang chung truc tiep cho filter-only.

Working claim de kiem chung:

> Repair co rang buoc trong intrinsic subspace cua delayed LoRA innovation
> co the cai thien danh doi chat luong, late-update harm va chi phi server
> trong asynchronous heterogeneous-rank federated adaptation.

Chua ket luan claim nay da dung. Neu giu safety-first thesis cu, can chung minh
safety gain va quality non-inferiority cho primary method da chon. Khong chon
Core cho accuracy va RIFT-filter cho safety roi gan ca hai cho mot method.

## 2. Findings trong guide

| Muc do | Vi tri | Van de va anh huong |
|---|---|---|
| P1 | Guide sections 0, 18, 19; Core research plan | Filter thesis va server-repair method chua dong bo. Doi ten dung khong du; can doi chung de quy loi ich cho repair. |
| P1 | Week 9 exit criterion | Train tren Dolly rieng khong chung minh checkpoint classification giu nang luc generation. Neu can retention claim, evaluate chinh checkpoint classification, khong train tiep truoc khi probe. |
| P1 | Week 8 / 10 | Hard slice gop non-IID, high delay, hetero rank. Chua tach duoc tac dung async khoi tac dung server learning. Them task moi khong tu giai quyet duoc. |
| P1 | Week 8 final board | Mot so provenance dirty, chi 7 late events/run; QNLI Core late harm 19.05% so voi Align-calibration 11.90%. Khong nen viet Core safest moi task. |
| P2 | Week 6 / 7 / 27 | Nhieu full frameworks va buffered integration la pham vi lon. Chi bat buoc neu claim can so truc tiep framework do hoac can buffered deployment. |
| P2 | Week 9 implementation update | 6-method/36-dev/72-confirmation la thong tin cu; v4 la 7-method/42/84. Budget/concise la cohort khac nua. |
| P2 | Sections 19, 29 va configs | Nguong late/acceptance khac giua van ban va protocols. Can bang protocol version; khong chinh nguong cu theo ket qua de pass. |
| P2 | Week 12 | Viet paper/thesis qua muon neu doi den tuan cuoi. Method, assumptions, setup va bibliography nen viet ngay. |

Nguon: [guide](../../RIFT_LoRA_Research_Guide_12_Weeks.md),
[Core plan](../week8/rift_core_research_plan_vi.md),
[final board](../week8/rift_core_final_results_board_vi.md),
[review readiness truoc](rift_12_week_paper_readiness_review_vi.md).

## 3. Dolly co tien le khoa hoc khong?

Co. Nhung can phan biet dataset huan luyen, tap danh gia va metric.

| Cong trinh | Thuc nghiem trong nguon | Y nghia voi RIFT |
|---|---|---|
| FedHDS, Findings ACL 2025 | Dolly-15K, non-IID, LoRA; bao cao ROUGE-L. Appendix D.4 tach 7 task train/1 task test, 200 clients. | Tien le truc tiep cho federated instruction tuning va ROUGE-L; khac QA subset/group split cua ta. |
| AlignFed | Dung Dolly; Table IV ghi Dolly (MMLU score), 66.65/66.66 cho sync/async. | Co tien le trong async FL, nhung khong so 66.66 voi ROUGE-L cua ta. |
| FedEx-LoRA | GLUE cho NLU va E2E NLG voi GPT-2 cho generation. | Generation co gia tri bo sung; khong co yeu cau phai la Dolly. |
| GLoRA | GLUE va SuperNI, ROUGE-L tren in-domain va unseen tasks. | Neu claim cross-task instruction generalization, task-heldout phu hop hon chi random examples heldout. |

Nguon truc tiep: [FedHDS paper, Table 2 va Appendix D.4](https://arxiv.org/html/2410.10926v2),
[FedHDS publication](https://aclanthology.org/2025.findings-acl.803/),
[AlignFed, Section V](https://arxiv.org/html/2606.08197v1),
[FedEx-LoRA, Section 5](https://arxiv.org/html/2410.09432v3),
[GLoRA, Section 5.4](https://arxiv.org/html/2605.06733v1).

Bang dataset Week 1 ghi Dolly "Score 66.66" chua du ro metric. Khi viet paper,
can ghi dung nhan MMLU cua Table IV; khong coi day la moc ROUGE can dat.

## 4. Dolly hien tai kiem tra duoc gi?

Huu ich: chuyen tu classification candidate loss sang response-token loss, xem
filter/repair co hoat dong voi sequence supervision va free generation hay khong.
Task voi objective khac co the phat hien loi ich chi rieng cho class scoring.

Khong tu chung minh: factual accuracy cao, general instruction following,
khong catastrophic forgetting sau classification, hay xu ly staleness tot hon.
Cac claim sau can evaluator/doi chung dung voi cau hoi tuong ung.

Status hien tai:

- Confirmation v4: 22/84 jobs, chua co RIFT trong output notebook2a193dea41.
- Development v4: 31/42 jobs; non-IID du 7 methods x 3 seeds, IID thieu 11 jobs.
- Budget/concise: tooling va data preflight, chua co Qwen training results.

Trong development non-IID, Core NLL 1.634475 so voi Spectral 1.688056, nhung
ROUGE-L 0.222832 so voi 0.245266. Core co NLL tot nhat ca 3 seed, nhung output
ngan va recall thap hon. Do la trade-off can bao cao, khong xoa generation
result vi no khong thang moi metric. Xem [bao cao moi](week9_kaggle_c8f9899225_development_results_vi.md).

De xuat: giu Dolly la supplementary generation check; hoan tat 11 development
jobs con lai khi co compute, nhung chua tu dong mo budget/concise study hoac
bat buoc hoan tat 84 confirmation jobs truoc moi cong viec khac. Cohort chua
du thi ghi partial; viec thu hep scope khong bien gate chua pass thanh pass.

Neu thesis chi claim calibration-assisted async LoRA cho NLU, generation co the
nam phu luc. Neu abstract claim general generative LLM tuning, can mot experiment
generation du manh va quality metrics, khong chi dua vao ket qua classification.
Neu can kiem tra hoi tu, learning curve tren QNLI/MNLI cung tra loi duoc;
khong nhat thiet phai toi uu Dolly den ROUGE cao moi duoc chuyen Week 10.

## 5. RTE va GLUE: da ai lam? Repo ta da lam chua?

GLUE la bo benchmark; RTE la mot task entailment hai lop trong bo do.

- FedRot-LoRA Section 5.1 dung SST-2, QNLI, MNLI, QQP, RTE voi RoBERTa-large.
  [Paper](https://arxiv.org/html/2602.23638v3).
- FedEx-LoRA dung CoLA, RTE, MRPC, SST-2, QNLI, STS-B; repo tac gia co lenh RTE.
  [Official implementation](https://github.com/CERT-Lab/fedex-lora).
- GLoRA bao cao MNLI-m/mm, SST-2, QQP, QNLI; RTE khong nam trong GLUE matrix do.
  [Paper, Section 5.2](https://arxiv.org/html/2605.06733v1).

Repo hien co SST-2, QNLI, MNLI-m/mm va results; do da la selected GLUE experiments.
MNLI-m/mm la hai evaluation views cua MNLI, khong phai hai independent task
families. Chua thay RTE experiment config/result hay dedicated tests; RTE xuat
hien trong literature matrix Week 1. Generic prompt_template hook khong dong
nghia RTE da duoc validate end-to-end.

Nguon code: [prompt/label mapping](../../scripts/run_kaggle_3b.py),
[confirmation config](../../configs/rift_core_heldout_confirmation_matrix.json).
Khong goi custom heldout/subsample cua ta la official GLUE leaderboard score;
khong so truc tiep voi paper dung model, split, budget va federation setup khac.

## 6. Co can them RTE hay task GLUE khac?

| Task | Cau hoi moi | De xuat |
|---|---|---|
| SST-2 | Sentiment, cheap sanity va quality-safety check | Giu |
| QNLI | Answer-entailment; hien co safety/quality trade-off can giai thich | Giu, uu tien mechanism studies |
| MNLI-m/mm | Three-class inference, matched/mismatched domain views | Giu; ve sau evaluate hai views tu cung checkpoint neu training identity khop |
| RTE | Two-class entailment trong small-data setting | Optional; uu tien neu claim data scarcity/calibration leverage |
| QQP | Paraphrase detection, bo sung task family va nhieu eval data | Lua chon dau tien neu muon mo rong NLU diversity |
| MRPC | Paraphrase voi data nho | Phuong an thay QQP cho study nho; khong can ca hai ngay |
| CoLA / STS-B | Acceptability / similarity regression | Hoan; can metric/objective rieng va khong truc tiep giai dap async mechanism |

RTE co 2,490 train va 277 validation examples; nhan hai lop entailment/not_entailment.
QQP validation co 40,430 examples. [GLUE dataset metadata](https://huggingface.co/datasets/nyu-mll/glue/blob/main/README.md).

RTE validation 277 cau khong giup do chenh lech nho ro hon tap 1,024 cau hien
co: 1 cau la khoang 0.36 diem phan tram. Nhieu seed do bien thien training,
khong tao them cau eval doc lap. Khong reuse eval_offset=2048 hoac eval_examples=1024
cua QNLI vao RTE. Neu dung validation nhu final research heldout, phai reserve
development va calibration tu train truoc va ghi dung ten split; labels cua
official GLUE test khong nen duoc gia dinh san co de tinh local accuracy.

RTE khong tu tao low-data ablation neu moi task deu chi dung 512 client examples.
Can khai bao client-budget sweep va ti le calibration/client data; khong tang
calibration toi muc server co phan lon supervision ma khong bao cao chi phi.
RTE prompt can entailment hai lop, khong copy ba labels true/unknown/false cua MNLI.

QQP cung can ID/text/pair overlap audit, stratified sampling va Accuracy + F1.
CoLA can MCC; STS-B la regression va correlation, khong nhap thang vao binary
class-NLL pipeline. Thong tin task/label duoc mo ta trong
[GLUE dataset card](https://huggingface.co/datasets/nyu-mll/glue/blob/main/README.md).

## 7. Chi tiet nen cat/giam va nhung gi khong nen cat

Nen giam:

1. Bat buoc run tat ca literature baselines tren moi task, rank, delay va model.
   Chon nearest mechanisms va it nhat doi chung async phu hop; giu fidelity labels.
2. VAST/MTiP variants cu trong moi matrix moi. De historical motivation/phu luc,
   tru khi chung truc tiep kiem tra mot hypothesis con theo duoi.
3. Toan bo budget x prompt x seed x task x model Cartesian matrix.
   Screen tren dev task dai dien, chi confirm nhung cau hoi da chon truoc.
4. Buffered ecosystem nhu dieu kien bat buoc neu primary claim chi immediate async.
   Neu van claim hon full AlignFed buffered, phai co comparison tuong thich.
5. 7B, family thu hai va full GLUE suite truoc khi matched-server controls xong.
6. Exact mid-job resume nhu research deliverable bat buoc. Day la nang cap van hanh;
   chi uu tien khi job dai hon gioi han phien va lam mat nhieu compute.
7. Claim stateless/privacy/uplink reduction/general reasoning neu khong co
   mechanism va bang chung tuong ung; khong them experiment cho claim khong can.

Khong nen cat:

1. Same-client-budget comparisons va server-training controls cung data/compute.
   Raw + server LoRA optimization va server-only calibration control can kiem
   tra loi ich co chi do hoc them o server; khong can train tap trung toan bo
   dataset cho moi seed de tra loi cau hoi nay.
2. RIFT vs Diag vs Core, bo delay dependence, bo repair/gate co muc dich.
3. No-delay/low/high-delay controls, IID/non-IID va homo/hetero rank.
   Factorial nho tren mot task truoc, tach rank khoi latency/client-label assignment.
4. Calibration size/shift, independent monitor, cumulative harm, late counts,
   acceptance, slow-client quality va server cost.
5. Paired seeds, data/provenance audit, frozen confirmation va negative results.
6. Algebra/gradient tests, assumptions va proof dung pham vi; notebook reproduce.

## 8. Roadmap gon hon, de xuat cho cac phan con lai

| Week | Deliverable cot loi | Scope gioi han |
|---|---|---|
| 1 | Literature matrix + primary hypothesis + danh gia novelty | Doc rong, khong bat buoc implement tat ca |
| 2 | Innovation/SVD/gradient math, tests va assumptions | Tach invariance cua input khoi full optimizer |
| 3 | Data roles, content audit, partition va async trace | Chuan bi SST-2/QNLI/MNLI; khong can full GLUE |
| 4 | Small-model kill-test va negative controls | Giu ket qua cu, khong lap lai neu identity hop le |
| 5 | Filter/Diag/Core API va numerical hardening | Khong refactor lon chi de dep code |
| 6 | Closest baselines + server-budget matched controls | Bat buoc attribution; full frameworks theo claim |
| 7 | Delay/rank/data mechanism controls | Buffered optional neu claim immediate async |
| 8 | Main NLU matrix + paired analysis | 3 task families, 4 eval views; fix provenance/coverage |
| 9 | Review Dolly transfer trade-off + chot primary method/claim | Hoan tat dev neu co budget; generation secondary, chua mo rong benchmark |
| 10 | Mechanism, calibration robustness, server-compute accounting | Uu tien hon RTE/QQP hay tang ROUGE |
| 11 | Clean confirmation + selected 3B transfer | 1-2 task dai dien va controls chinh, khong nhan toan matrix |
| 12 | Manuscript/thesis, figures, release, reproduction va slides | Method/Setup/BibTeX bat dau truoc tuan nay |

Day la deliverable map, khong reset lich de chay lai Weeks 1-8. Cach chot cu the:
giua Week 9-10, tap trung QNLI (safety trade-off) va MNLI (Core/Diag difference),
giu SST-2 sanity va ca hai MNLI views. Chon primary method tren development,
khong doi theo moi heldout task. Dung Dolly nhu bang chung bo sung kem limitation.

Loi khuyen truoc "chay not v4" phu hop neu muc tieu la hoan tat cohort. Sau
review scope, no khong phai ly do khoa cac ablation cot loi cho den khi moi
Dolly job xong. RTE khong bat buoc; QQP/RTE chi them khi co cau hoi moi da khai
bao. Khong loai bo ket qua bat loi hay tuyen bo da pass mot gate da bo khoi scope.
