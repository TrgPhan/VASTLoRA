# Week 9: development theo ngân sách và prompt

## Mục tiêu và phạm vi

Kiểm tra Qwen2.5-1.5B có tiếp tục cải thiện khi tăng ngân sách, và ROUGE-L tăng
do chất lượng câu trả lời hay do độ dài. Không chọn seed theo kết quả, không
tự động chuyển kết quả development thành GO confirmation.

Preset nằm ở `configs/week9_generation_budget_study.json`. Runner mở rộng là
`scripts/run_week9_generation.py`, dùng tùy chọn `--study budget` hoặc
`--study concise`. Không truyền `--study` thì runner dùng matrix cũ như trước.

| Thuộc tính | Thiết lập |
| --- | --- |
| Model | Qwen2.5-1.5B-Instruct, revision đã pin, NF4 |
| Methods | Raw, Spectral surgery, AlignFed calibration, RIFT-core |
| Seeds cố định | 9101, 9102 |
| Regime | noniid_high_staleness, immediate async, 4 client |
| Client rank | 2, 4, 8, 4; server rank 8 |
| Local learning | 1 step/return, batch 1, LR 0.0002 |
| Calibration/monitor | 24 gradient, 48 gate, 48 monitor |
| Client pool | 512 mẫu |
| Eval | 128 câu validation cố định, không dùng test để chọn ngân sách |
| Ngân sách | 8 warmup + 512 measured returns |
| Mốc đánh giá/lưu adapter | 64, 256, 512 measured returns |
| Lượt trình mẫu tại các mốc | 72, 264, 520; có hoàn lại, không phải epoch |
| Max new tokens | 128, greedy, giống nhau giữa các arm |
| Tổng job | 8 job/arm, 16 job cho cả budget và concise |

`budget` dùng chat prompt hiện tại. `concise` thêm chỉ dẫn trả lời trực tiếp,
ngắn gọn vào user message ở cả training, calibration và evaluation. Đây là
ablation prompt toàn pipeline, không chỉ cắt output lúc chấm điểm.

Cả hai arm lọc theo giao của các mẫu vừa giới hạn token dưới cả hai prompt.
Preflight thực tế giữ 2,052 train / 434 validation / 467 test; hash ID ba split
khớp giữa hai arm. Train pool 512 và calibration 24/48/48 đều đủ cho cả hai seed.
Pool này khác cohort v4 cũ, nên không dùng lại các result v4 ở mốc 64 như một
run cùng protocol. Một đường cong chạy liên tục chỉ huấn luyện một lần đến 512.

## Preflight và smoke

Chạy trong checkout đã cài dependencies dự án, gồm extras `scale,dev,generation`.
Trước job dài cần commit/freeze source và config; kết quả từ worktree dirty chỉ
được xem là debug, không thuộc cohort sạch được launcher tự động tái sử dụng.

```powershell
python scripts/run_week9_generation.py --study budget --dry-run --output-root outputs/week9_budget_dev_v1
python scripts/run_week9_generation.py --study budget --prepare-only --output-root outputs/week9_budget_dev_v1
python scripts/run_week9_generation.py --study budget --plan-only --output-root outputs/week9_budget_dev_v1
python scripts/run_week9_generation.py --study concise --prepare-only --output-root outputs/week9_concise_dev_v1
python scripts/run_week9_generation.py --study concise --plan-only --output-root outputs/week9_concise_dev_v1
```

Các lệnh trên không train và không load trọng số Qwen; prepare-only cần dataset
và tokenizer. Đã chạy preflight của cả hai arm trong lần triển khai này.

Smoke GPU local, chỉ một method trước:

```powershell
python scripts/run_week9_generation.py --study budget --smoke --method raw --gpu 0 --max-jobs 1 --output-root outputs/week9_budget_smoke_v1
```

Smoke dùng 1 warmup + 5 returns, eval4, lưu mốc 2/5. Không nhập smoke vào bảng
development. Có thể bỏ `--method raw` để smoke đủ bốn method.

## Chạy development

Khởi đầu với tối đa hai job mới mỗi phiên trên T4 x2:

```powershell
python scripts/run_week9_generation.py --study budget --gpu 0 --gpu 1 --max-jobs 2 --output-root outputs/week9_budget_dev_v1
```

Khi kết quả budget đủ để đánh giá, chạy arm concise riêng:

```powershell
python scripts/run_week9_generation.py --study concise --gpu 0 --gpu 1 --max-jobs 2 --output-root outputs/week9_concise_dev_v1
```

Mỗi GPU chạy một job, không gộp VRAM. Local 4GB chỉ dùng `--gpu 0`, nên khởi đầu
`--max-jobs 1`. Một job 512 returns dài hơn đáng kể so với run cũ; không giả định
8 job sẽ hoàn thành trong một phiên Kaggle. Giới hạn job không thay đổi ngân sách
mỗi job hay loại seed khỏi matrix phân tích.

Có thể lọc `--method rift_core --seed 9101` để chạy một job cụ thể. Lọc chỉ chọn
job thực thi; bảng tổng hợp vẫn báo các method/seed/mốc còn thiếu.

Kết quả hoàn chỉnh, cùng config và implementation sạch sẽ được skip khi gọi lại.
Trên Kaggle phiên mới, cần mount output cũ và dùng `--resume-root PATH_TO_ROOT`
để import các run hoàn chỉnh. Đầu ra cũ không tự xuất hiện trong phiên mới.

OOM hoặc worker error dừng các worker còn lại; không tự giảm batch/budget hoặc
đổi method. `--retry-incomplete` lưu trữ run dở rồi chạy lại từ đầu seed.

Notebook `kaggle_qwen_1_5b_rift_week9_generation.ipynb` hiện vẫn pin commit v4 cũ.
Nó chưa tự tải các thay đổi local này. Cần publish source mới lên GitHub và pin
commit mới trước khi dùng luồng notebook tải repo; không chỉ đổi MODE trong
notebook cũ rồi kỳ vọng có preset mới. Lượt này hoàn thiện code/CLI, chưa push.

## Artifacts và phân tích

Ví dụ thư mục mốc đầu tiên:

```text
outputs/week9_budget_dev_v1/dolly_short_qa/noniid_high_staleness/raw/raw_seed9101/
  milestones/returns_0064/
    adapter.pt
    eval_details.csv
    events.csv
    metrics.json
  milestones/returns_0256/...
  milestones/returns_0512/...
  result.json  (chỉ có khi toàn bộ job kết thúc)
```

`metrics.json` của mốc được ghi sau cùng, kèm hash adapter/CSV; analyzer kiểm tra
identity/config và hash trước khi dùng. Một job bị ngắt ở 200 returns vẫn có
thể phân tích mốc 64 đã hoàn tất; mốc 256/512 được báo thiếu.

```powershell
python scripts/analyze_week9_learning_curve.py --input-dir outputs/week9_budget_dev_v1
python scripts/analyze_week9_learning_curve.py --input-dir outputs/week9_concise_dev_v1
```

Mỗi arm xuất `learning_curve_analysis/` với:

- `runs.csv`, `summary.csv`, `results.md`, `status.json`: từng seed và trung bình
  tại mỗi ngân sách, số mốc thiếu, trạng thái development, cảnh báo provenance.
- `learning_curves.png`: NLL, ROUGE-L và độ dài output theo measured returns.
- `correctness_template.csv`: 32 câu evaluation đầu cố định cho mỗi checkpoint,
  có question/context/reference/prediction, không có tên method/seed trong bảng.
- `correctness_key.csv`: bảng ánh xạ reviewer ID sang method/seed/budget; giữ riêng
  khỏi người chấm. Không có LLM judge hay correctness tự bịa.

Điền correctness và notes vào template theo rubric được thống nhất trước khi
chấm: ví dụ đúng / đúng một phần / sai / không đủ thông tin. Analyzer giữ các
annotation đã điền khi tạo lại template với cùng prediction ID. Đây là audit
development có chấm mù tên method, không phải một benchmark factual accuracy
hoàn chỉnh hoặc một tập test mới độc lập. Reviewer có thể đoán method từ văn
phong; tránh gọi quy trình này là mù tuyệt đối.

Metric bổ sung: ROUGE-L precision/recall, mean generated tokens, limit rate,
sample presentations, số mẫu client unique, tổng input tokens (prompt+response),
tổng supervised response tokens (gồm EOS), harmful/late harmful, acceptance.
Số token/mẫu client gồm warmup, không bao gồm các forward/backward calibration
của server. Thời gian elapsed gồm công việc server và evaluation; không gọi nó
là thời gian local training thuần. Những job có nhiều mốc còn tăng chi phí eval.

`scripts/analyze_week9_generation.py` vẫn tổng hợp các run hoàn thành, nay hiển
thị thêm precision/recall/độ dài cho kết quả mới. Kết quả cũ thiếu các cột đó
được giữ là chưa có, không gán bằng 0.

## Checkpoint dùng được đến đâu?

Adapter checkpoint cho phép đánh giá lại model tại mốc cũ mà không train lại:

```powershell
python scripts/evaluate_week9_checkpoint.py --checkpoint-dir outputs/week9_budget_dev_v1/dolly_short_qa/noniid_high_staleness/raw/raw_seed9101/milestones/returns_0064 --dry-run
python scripts/evaluate_week9_checkpoint.py --checkpoint-dir outputs/week9_budget_dev_v1/dolly_short_qa/noniid_high_staleness/raw/raw_seed9101/milestones/returns_0064 --output-dir outputs/week9_recheck_raw9101_return64
```

`--dry-run` kiểm tra adapter/metadata/CSV mà không load backbone. Re-evaluation
dùng lại model revision, prompt và evaluation identity; ghi kết quả vào thư mục
mới. Không tính lần đánh giá này là một seed bổ sung.

Checkpoint này CHƯA hỗ trợ tiếp tục train chính xác từ return64: nó không chứa
mọi stale snapshot/history/RNG/coordinator state để tiếp tục async trajectory.
Không được đổi tên nó thành resume checkpoint. Resume giữa các job hoàn chỉnh
được hỗ trợ; một job bị ngắt vẫn cần restart từ seed nếu muốn chạy nốt training.

## Chọn bước tiếp theo

1. So NLL/ROUGE/correctness và harmful cùng seed ở 64/256/512, nhìn cả hai seed,
   không chỉ mean hoặc seed thắng. Checkpoint cùng run không phải seed độc lập.
2. So hai prompt ở cùng ngân sách và cùng method. Nếu ROUGE tăng nhưng recall
   hoặc correctness giảm, không kết luận model thông minh hơn chỉ vì ROUGE.
3. Nếu NLL và correctness còn cải thiện rõ, chọn ngân sách phù hợp với chi phí.
   Nếu chỉ NLL giảm còn correctness kém, cần nghiên cứu dữ liệu/model/objective.
4. Ghi quyết định vào protocol mới, khóa source/config trước confirmation mới.
   Không trộn baseline 64 returns với RIFT-core 512 returns. Held-out v4 đã xem
   không trở thành tập xác nhận mới chỉ nhờ đổi tên folder/config.

Chưa tự động tạo confirmation mới vì chưa có kết quả development để chọn ngân
sách/prompt, và chưa xác định tập test chưa dùng trong lựa chọn cấu hình.

## Kiểm chứng triển khai

- 108 test liên quan generation, launcher, analysis, tokenizer, paper baseline
  integration, objective và core repair đã pass.
- Với cả 4 method, bật mốc eval không thay đổi event trace hay final predictions
  trên tiny PEFT; evaluator test cố ý tiêu thụ Python/NumPy/Torch RNG để kiểm tra
  trạng thái được khôi phục. Mốc đầu khớp run độc lập dừng sớm cùng ngân sách.
- Kiểm tra checkpoint load an toàn, CSV bị sửa bị từ chối, analyzer đọc mốc từ
  job chưa có result.json, xuất đồ thị/template, giữ annotation khi chạy lại.
- Dữ liệu thật đã prepare cả hai arm; split hashes khớp và đủ mẫu cho cả hai seed.
- Chưa chạy các job Qwen dài trong lượt triển khai này; không có số liệu mới
  để kết luận tăng ngân sách hoặc prompt ngắn đã thắng.
