# Review ROUGE-L Qwen2.5-1.5B, Week 9

Ngày review: 2026-09-12. Nguồn: `outputs/kaggle_notebook2a193dea41/week9_v4_confirmation`.
Commit chạy trên Kaggle: `0b9523f571ba5217908acf5943c95642ff400a99`.

## Kết luận

Các metric đã lưu khớp với câu trả lời và loss trong artifact. Chưa phát hiện lỗi
tính ROUGE-L, nhầm tập đánh giá giữa các method, hoặc chồng lấn ID/context giữa
client, calibration, monitor và evaluation trong 22 run hoàn thành.

Tuy nhiên, chưa thể gọi đây là mức năng lực tối đa hoặc mức chuẩn của Qwen2.5-1.5B.
Đây là Qwen2.5-1.5B-Instruct NF4, một subset Dolly được lọc độ dài, một đáp án tham
chiếu/câu, 72 bước client với batch 1, và greedy generation giới hạn 128 token.
Đã có đối chứng nhỏ trên sáu câu giữa NF4 sạch, QLoRA preparation, PEFT adapter zero
và checkpoint không lượng tử hóa FP32/CPU: một số lỗi kiến thức vẫn có ở checkpoint
sạch. Chưa có đối chứng full held-out không lượng tử hóa, centralized SFT cùng
ngân sách, hoặc đường cong đủ dài để kết luận hội tụ. Không nên giải thích mặc
định rằng mọi cấu hình của mô hình 1.5B chỉ làm được đến đây.

Output hiện tại có 22/84 job, tất cả thuộc `noniid_high_staleness`. Chưa có kết quả
RIFT/RIFT-diag/RIFT-core hoặc IID trong download này, nên chưa thể kết luận RIFT GO.

## Kết quả so sánh cùng seed

Các hàng final dưới đây cùng 4 seed 9201-9204, cùng 256 câu held-out.
Raw, Freshness, AlignFed calibration thực tế đã đủ 6 seed; Spectral mới có 4.
Hàng ban đầu là checkpoint chưa huấn luyện client, với output giống nhau trong cả 22 run.
ROUGE-L dùng thang 0-1, không phải tỷ lệ câu đúng.

| Method | Token NLL giảm tốt | ROUGE-L tăng tốt | Exact Match | Chạm giới hạn sinh | Số từ output trung bình |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen ban đầu, NF4 | 2.160955 | 0.160897 | 0.39% | 37.50% | 71.77 |
| Raw | 1.868756 | 0.223088 | 1.37% | 16.11% | 43.61 |
| Freshness | 1.951348 | 0.197436 | 0.68% | 21.97% | 54.35 |
| AlignFed calibration | 1.864692 | 0.225269 | 1.46% | 15.82% | 42.61 |
| Spectral surgery | 1.851267 | 0.226549 | 1.66% | 13.09% | 38.76 |

Spectral có trung bình NLL/ROUGE-L tốt nhất trong phần đã hoàn thành. Khoảng cách
ROUGE-L với AlignFed chỉ 0.001280, chưa có kiểm định để gọi là thắng chắc chắn.
`alignfed_calibration` là whole-update calibration gate; `spectral_surgery` là
per-return smooth_abs/L1. Hai tên này không có nghĩa full AlignFed hoặc full
post-hoc Spectral Surgery theo paper.

### Precision và recall nằm ở đâu?

Evaluator gốc lấy `.fmeasure` từ kết quả `RougeScorer`, lưu thành `rouge_l`.
Nó chưa lưu `.precision`/`.recall` vào `result.json`, nên notebook không hiển thị
hai cột này. Đây là thiếu thông tin báo cáo, không phải tính ROUGE-L sai.
Script `diagnose_week9_rouge.py` tính lại cả ba từ prediction/reference gốc:

| Method | ROUGE-L precision | ROUGE-L recall | ROUGE-L F1 đã báo cáo |
| --- | ---: | ---: | ---: |
| Qwen ban đầu, NF4 | 0.118180 | 0.470314 | 0.160897 |
| Raw | 0.207896 | 0.419598 | 0.223088 |
| Freshness | 0.171218 | 0.441817 | 0.197436 |
| AlignFed calibration | 0.212043 | 0.416729 | 0.225269 |
| Spectral surgery | 0.222367 | 0.397388 | 0.226549 |

Các hàng final cùng seed 9201-9204. Precision = số từ thuộc chuỗi con chung dài
nhất / số từ output; recall = số từ thuộc chuỗi đó / số từ reference, sau bước
tokenization/stemming của ROUGE. Đây không phải precision phân loại hay factual
accuracy. F1 được tính trên từng câu rồi lấy trung bình, nên không bằng harmonic
mean của hai cột precision/recall trung bình trong bảng.

## Vì sao ROUGE-L thấp

### 1. Câu trả lời dài hơn đáp án rất nhiều

Đáp án tham chiếu trung bình chỉ 15.70 từ theo tokenizer của ROUGE. Qwen ban đầu
sinh 71.77 từ, Spectral sau huấn luyện vẫn sinh 38.76 từ. Có 71/256 đáp án chỉ dài
tối đa 5 từ: trung bình 2.30 từ, trong khi output ban đầu ở nhóm này dài 62.63 từ.

ROUGE-L F1 dựa trên chuỗi con chung dài nhất, bị giảm precision khi output có nhiều
từ ngoài đáp án. Code dùng `RougeScorer(["rougeL"], use_stemmer=True)` của thư viện
Google, không phải metric tự chế. [Mã nguồn ROUGE chính thức](https://github.com/google-research/google-research/blob/master/rouge/rouge_scorer.py).

Ví dụ source_id 1971: đáp án `Albion`, output ban đầu có đúng từ Albion nhưng kéo
dài đến 128 token; ROUGE-L chỉ 0.019417. Output còn chứa thông tin phụ không đáng tin,
nên việc chứa từ đáp án cũng không chứng minh toàn bộ câu trả lời đúng.

### 2. Có lỗi kiến thức thật, không chỉ diễn đạt khác

Đã đối chiếu câu hỏi với Dolly revision đã pin trong cache:

- source_id 1380: hỏi giải SAG lần 27 trao sau khi qua đời; reference là Chadwick
  Boseman. Base trả lời James Dean; Raw seed 9201 trả lời Marlon Brando.
- source_id 5640: hỏi màu cờ Mỹ; reference là red/white/blue. Raw seed 9201 trả lời
  có sáu màu, thêm green/purple/gold, nhưng ROUGE-L vẫn đạt 0.315789 vì có từ trùng.
- source_id 6111: hỏi kỷ lục của Neeraj Chopra; reference `89.94 m`. Base từ chối
  vì không có thông tin cập nhật, còn Raw seed 9201 chuyển sang thông tin sai về
  người và môn thể thao. Đây cũng là câu hỏi phụ thuộc thời điểm, không có ngày
  trong prompt để xác định rõ mốc tham chiếu.

Các ví dụ là minh họa định tính, không phải đo factual accuracy trên toàn bộ test.
Dolly cũng công bố hạn chế về sai sót kiến thức và chất lượng nguồn/annotator.
[Dataset card Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k/blob/main/README.md).

### 3. Phần lớn test là open-QA

Test có 209 câu open-QA và 47 câu closed-QA. Với Spectral trên cùng 4 seed:

| Nhóm | Số câu mỗi seed | ROUGE-L ban đầu | ROUGE-L Spectral final |
| --- | ---: | ---: | ---: |
| Open-QA | 209 | 0.146183 | 0.208826 |
| Closed-QA | 47 | 0.226324 | 0.305360 |

Open-QA phụ thuộc kiến thức có sẵn nhiều hơn; closed-QA có context hỗ trợ.
Chênh lệch này phù hợp với giả thuyết giới hạn kiến thức/context, nhưng không phải
ablation nhân quả vì hai nhóm chứa câu hỏi khác nhau.

### 4. Ngân sách huấn luyện rất nhỏ, chưa có bằng chứng hội tụ

Config thực chạy: 8 warmup + 64 measured returns, `local_steps=1`,
`local_batch_size=1`, `gradient_accumulation_steps=1`, LR 0.0002, LoRA trên
`q_proj/v_proj`, server rank 8, client rank 2/4/8/4. Có 4 client với pool 512 mẫu.

Tổng cộng 72 lượt trình mẫu cho local optimizer, tương đương 0.140625 lần kích
thước pool nếu chỉ chia số lượt cho 512; đây KHÔNG phải một epoch thực vì sample
có hoàn lại và client nhanh xuất hiện nhiều hơn. Calibration/gate dùng dữ liệu
riêng, không được tính như mẫu client đã học. Việc dành 512 mẫu không đồng nghĩa
đã train hết 512 mẫu, càng không phải 512 epoch.

Trong cả 22 run, monitor loss vẫn giảm trong 8 returns cuối, mức giảm khoảng
0.0263-0.0888. Đây là bằng chứng còn tiến triển trên monitor, chưa chứng minh
held-out factual accuracy sẽ tăng nếu kéo dài. Không được dùng việc NLL giảm
để tự động khẳng định hội tụ hoặc accuracy cao.

### 5. Cải thiện ROUGE hiện tại có thành phần thích nghi độ dài

So base với Spectral (4 seed), mean ROUGE precision tăng 0.1182 -> 0.2224,
nhưng recall giảm 0.4703 -> 0.3974. Câu trả lời ngắn hơn, tỷ lệ chạm giới hạn sinh
giảm. Điều này hỗ trợ giải thích rằng một phần cải thiện đến từ kiểu trả lời gọn
hơn, chưa thể quy toàn bộ cho tăng kiến thức. NLL đo xác suất token reference
với teacher forcing; generation tự sinh nên hai hành vi có thể khác nhau.

Không nên tăng `max_new_tokens` một cách mặc định: có thể giúp câu bị cắt, nhưng
cũng có thể kéo dài nội dung sai và làm ROUGE precision thấp hơn. Tỷ lệ chạm giới
hạn cao xác nhận output bị cắt; chưa đo được phần điểm mất do cắt vì chưa có đối
chứng sinh dài hơn cùng prompt.

## Kiểm tra đã thực hiện

- Recompute ROUGE-L và EM từ 11,264 dòng baseline/final: khớp từng dòng và tổng hợp.
- NLL tổng hợp, generation-limit rate và số câu khớp `result.json`.
- Validator artifact xác nhận 22 run: sample/context không trùng vai trò, trace
  đủ 72 returns, harmful/late harmful khớp monitor delta; data/schedule giữa các
  method cùng seed khớp nhau.
- Cả 22 run có cùng baseline predictions và cùng evaluation identity.
- `generation.py` local khớp source snapshot đã tải từ Kaggle.
- 4 test trọng tâm về response-only loss, không lộ reference trong prompt và
  stop token đều pass. Test kiểm tra full teacher forcing trên tiny PEFT model.
- 3 test bổ sung với tokenizer Qwen đã pin đều pass, gồm collation, token budget,
  và đối chiếu loss/gradient với full teacher forcing trên tiny PEFT model.

Prompt dùng chat template, decode chỉ phần mới sinh, eval ở `model.eval()`,
greedy decoding, giữ stop IDs từ model/tokenizer, không cắt ngầm đáp án train.
Cách dùng chat template và bỏ prompt khỏi output phù hợp hướng dẫn Qwen.
[Model card Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).

Các kiểm tra này chưa định lượng suy giảm NF4 hoặc khác biệt kernel/runtime trên
toàn bộ test. Không có mốc ROUGE-L chuẩn áp dụng trực tiếp cho
subset/split/prompt riêng này trong model card; không thể lấy accuracy MMLU hoặc
điểm summarization để kết luận 0.2265 là đúng hay sai với kích thước 1.5B.

## Đối chứng model thật bổ sung

Đã chạy `scripts/probe_week9_model_loading.py` trên local với đúng checkpoint đã
pin, greedy decoding, cap 128 token và chat template như experiment. Sáu câu
được chọn thủ công để chẩn đoán: thủ đô Pháp, màu cờ Mỹ, 2 + 2, đọc context về
thành phố làm việc, câu SAG và Albion. Đây không phải sample ngẫu nhiên, không
dùng để báo cáo accuracy hoặc thay kết quả confirmation.

| Kiểm tra | Quan sát |
| --- | --- |
| NF4 sạch -> chuẩn bị QLoRA | 6/6 output giữ nguyên; sai khác NLL tối đa 0.005515 |
| QLoRA -> PEFT adapter zero | 6/6 output giữ nguyên; logits token đầu và NLL khớp tuyệt đối |
| Full teacher forcing -> evaluator suffix-logits | Sai khác NLL tối đa khoảng 0.00000501 trên sáu câu |
| Local PEFT-zero -> baseline Kaggle | Cả 3 câu thực nghiệm được đối chiếu (flag/SAG/Albion) có output giống hệt |
| NF4 vs FP32 không lượng tử hóa | Cả hai trả lời SAG là James Dean, sai so với reference Chadwick Boseman |

FP32/CPU cũng thêm mô tả sai về phần màu xanh của cờ Mỹ và trả lời dài. Cả NF4 và
FP32 đều trả lời đúng ý chính của câu thủ đô Pháp, 2 + 2 và câu đọc context.
Vì vậy, pipeline không làm model mất toàn bộ khả năng hiểu câu hỏi; lỗi kiến
thức và thói quen thêm nội dung đã tồn tại trước FL và trước adapter.

Đây là bằng chứng chống lại giả thuyết lỗi load/PEFT/eval gây ra các lỗi output
cụ thể đã kiểm tra. Nó không chứng minh mọi đường code huấn luyện đều đúng,
không tách riêng hoàn toàn precision khỏi CPU/GPU kernel, và không cho phép kết
luận NF4 không ảnh hưởng đến các câu khác. Muốn đo tác động quantization trung
bình cần chạy tập development đủ lớn, cùng runtime/device nếu bộ nhớ cho phép.

Ngay câu đúng `The capital of France is Paris.` so với reference `Paris.` cũng
chỉ có ROUGE-L F1 khoảng 0.2857. ROUGE-L thấp không thể diễn giải thành phần trăm
câu sai. Ngược lại, câu chứa red/white/blue rồi thêm các màu sai vẫn được điểm
overlap: cần đánh giá correctness riêng để kết luận chất lượng sử dụng.

Artifacts: `outputs/week9_rouge_review/loading_probe_nf4.json` và
`outputs/week9_rouge_review/loading_probe_fp32.json`. Không chạy training trong
đối chứng bổ sung này, không thay đổi logic method hay config confirmation.

## Bước kiểm chứng đề xuất

Phần chạy development theo ngân sách/prompt đã được triển khai, xem
[runbook budget study](week9_budget_study_runbook_vi.md). Chưa chạy job Qwen dài
để đánh giá kết quả của thay đổi ngân sách/prompt.

1. Mở rộng đối chứng sáu câu đã chạy thành 32-64 câu development cố định để so
   checkpoint không lượng tử hóa, NF4, và NF4 sau khi gắn PEFT với adapter zero.
   Giữ prompt/decoding đồng nhất, so NLL và output. Ưu tiên cùng runtime/device
   khi đủ VRAM để tách ảnh hưởng quantization khỏi khác biệt kernel.
2. Tạo protocol development mới, thử chỉ dẫn trả lời ngắn và trực tiếp cho mọi
   method, giữ lại câu hỏi và context. Không sửa prompt của confirmation đang
   chạy rồi trộn với kết quả cũ. Giữ cap 128 ban đầu để tách tác dụng của prompt.
3. Đo đường cong theo budget 64/256/512 measured returns trên development, cùng
   local steps và lịch cho mọi method; sau đó mới thử tăng local steps riêng.
   Ghi số lượt trình mẫu, số mẫu unique, token train và thời gian, không chỉ epoch.
4. Thêm centralized SFT cùng ngân sách để biết mất mát do async/non-IID đến đâu.
   Một centralized run với ngân sách lớn hơn có thể dùng làm mốc tham khảo,
   nhưng phải ghi rõ budget khác, không gọi là đối thủ cùng chi phí.
5. Bổ sung đánh giá factual correctness trên mẫu cố định được chấm mù method;
   giữ ROUGE-L/NLL làm hai góc nhìn. Báo cáo riêng open/closed-QA và độ dài,
   không đổi sang chỉ báo cáo nhóm dễ hoặc bỏ những câu seed thua.

Confirmation hiện tại vẫn có giá trị cho so sánh ở ngân sách đã khóa, nhưng mọi
quyết định chỉnh prompt/budget sau khi xem held-out cần một protocol mới và test
chưa dùng để chọn cấu hình. Tăng số câu test giúp giảm nhiễu, không tự chữa lỗi
kiến thức hoặc tăng ROUGE của model.

## Tái tạo phân tích

```powershell
python scripts/diagnose_week9_rouge.py outputs/kaggle_notebook2a193dea41/week9_v4_confirmation --output outputs/week9_rouge_review/diagnostics.json
python scripts/probe_week9_model_loading.py --precision nf4 --output outputs/week9_rouge_review/loading_probe_nf4.json
python scripts/probe_week9_model_loading.py --precision fp32 --output outputs/week9_rouge_review/loading_probe_fp32.json
```

Script `diagnose_week9_rouge.py` chỉ đọc result/CSV và ghi báo cáo riêng, không load
model. Script `probe_week9_model_loading.py` load checkpoint trong cache và chạy
inference, không train. Breakdown theo seed/category/limit/độ dài reference nằm
trong JSON diagnostics. Số dòng cộng qua các seed không phải số câu test độc lập:
mỗi run confirmation vẫn dùng cùng 256 câu.
