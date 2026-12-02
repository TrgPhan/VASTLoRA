# Các việc cần hoàn thiện trong nghiên cứu RIFT

Ngày rà soát: 02/12/2026. Tài liệu này ghi trạng thái kiểm tra mã và dữ liệu hiện có,
không thay thế kết quả thực nghiệm và không thay đổi nội dung khóa luận.

Tên dùng thống nhất trong tài liệu mới là RIFT, RIFT-Filter và RIFT-Diag, tương ứng
với `rift_core`, `rift` và `rift_diag` trong mã. Tên cũ trong tệp kết quả được giữ
nguyên để truy xuất. Không đổi nhãn của các bản ghi lịch sử khi tổng hợp.

## Phần có thể hoàn thiện mà không huấn luyện

| Đầu việc | Có thể thực hiện ngay | Điều kiện để kết luận hoàn tất |
|---|---|---|
| Đối chứng chỉ học ở máy chủ | Kiểm tra nhánh `server_only`, dữ liệu và ngân sách học; kiểm thử trên mô hình nhỏ | Có kết quả hợp lệ cùng giao thức với phép so sánh cần diễn giải |
| Tương đương No-repair | Đối chiếu cấu hình, mã nguồn, tập đánh giá và các hàm thực sự được gọi | Khôi phục được nguồn chạy, kể cả phần chưa commit, và kiểm tra những khác biệt có ảnh hưởng |
| Bán kính và độ nhạy | Kiểm tra cấu hình, đóng băng ma trận, đặt tiêu chí so sánh trước khi chạy | Có các cặp chạy chỉ thay yếu tố đang khảo sát, trên đầy đủ seed đã chọn |
| Chi phí | Kiểm kê thời gian, bộ nhớ, phần cứng và công việc đã tính trong log | Các số đo có cùng cách đo và điều kiện phần cứng đủ đối chiếu |
| Việt hóa hình | Sửa chữ trong nguồn vector, giữ nguyên ký hiệu, xuất hình và rà bố cục | Kiểm tra PDF khóa luận sau khi chèn hình, không chồng chữ hoặc phát sinh khoảng trống bất hợp lý |
| Thư mục tham khảo | Tra từng nguồn chính thức, đối chiếu tên, tác giả, năm, nơi công bố và DOI/URL | Có bảng kiểm từng mục, biên dịch không thiếu trích dẫn và kiểm tra liên kết trong PDF |

Việt hóa hình và rà tài liệu tham khảo không cần GPU. Các việc này có thể làm
ngay mà không thay đổi phương pháp hoặc số liệu. Đợt cập nhật GitHub hiện tại
chưa thay hình trong khóa luận và chưa hoàn thành kiểm tra trực tuyến toàn bộ
thư mục tham khảo; không đánh dấu hai việc này là đã xong.

## Đối chứng chỉ học ở máy chủ

`configs/rift_core_causal_study.json` đã khai báo `server_only` trong nhóm
`attribution`. Trong `scripts/run_kaggle_3b.py`, nhánh này bỏ bước tối ưu máy khách
và bắt đầu bước học phía máy chủ từ trạng thái hiện tại. `server_lora` khác ở chỗ
vẫn dùng cập nhật máy khách trước khi học thêm. Vì vậy, kết quả `server_lora`
không trả lời được câu hỏi liệu chỉ riêng dữ liệu có nhãn tại máy chủ đã đủ tạo
ra mức cải thiện quan sát được hay chưa.

Năm thư mục kết quả causal hiện có ở gốc workspace chứa lần lượt Raw,
Server-LoRA, No-repair, RIFT và RIFT-Diag. Mỗi thư mục có tám bản ghi, trên hai
seed 8101 và 8102. Không có `server_only` trong năm nhóm này. Kiểm kê thêm 1.569
tệp `result.json` dưới `outputs/` và `kaggle_outputs/` cũng chưa tìm thấy bản ghi
đọc được mang nhãn `server_only`; sáu tệp không đọc được JSON nên không được dùng
để suy ra kết quả. Đây là phạm vi kiểm kê tại máy, không phải khẳng định về các
phiên Kaggle chưa tải xuống.

Giao thức causal hiện đặt 96 lượt cập nhật được đo, trong khi Week 8 dùng 32 lượt.
Không ghép kết quả từ hai giao thức vào một bảng đối chứng cùng điều kiện.
Nếu muốn bổ sung đối chứng trực tiếp cho Week 8, cần giữ nguyên môi trường Week 8
và chỉ thay nhánh phương pháp; nếu dùng causal, cần so sánh trong cùng nhóm causal.

## Đối chiếu No-repair

Đã kiểm kê hai nhóm kết quả tại máy:

| Nhóm | Số bản ghi | Commit ghi trong kết quả | Bản ghi có worktree chưa sạch |
|---|---:|---|---:|
| RIFT, confirmation 1,5B | 24 | `5d34c84` | 6 |
| RIFT-Diag, confirmation 1,5B | 24 | `5d34c84` | 6 |
| No-repair, đối chứng Week 8 | 24 | `3a528c9` | 0 |
| Server-LoRA, đối chứng Week 8 | 24 | `3a528c9` | 0 |

Nguồn là `outputs/rift_core_confirmation_v3_1_5b` và
`week8_qwen15b_no_repair_server_lora_confirmation_v1`. Mỗi phương pháp có bốn
tập đánh giá và sáu seed. Số lượng đủ không tự xác nhận hai phiên bản triển khai
tương đương.

Đối chiếu cây cú pháp Python giữa hai commit cho thấy các định nghĩa trong
`peft_bridge.py`, `partitioning.py` và `lowrank/core.py` không đổi. Trong
`core_repair.py`, bản mới bổ sung lựa chọn bán kính cố định và các số đo chi phí;
mặc định vẫn dùng công thức bán kính giảm theo độ trễ như trước.

`objective.py` có thay đổi ở nhánh đo độ nhạy thành phần của Spectral, nhưng không
phải mọi thay đổi trong cùng tệp đều tác động đến RIFT. Ngược lại, runner có thay
đổi ở các hàm học máy khách, tạo batch phân loại, đánh giá, chọn ứng viên và điều
phối. Cần kiểm tra điều kiện kích hoạt từng nhánh trước khi kết luận có hay không
ảnh hưởng đến cấu hình lịch sử. So sánh cây cú pháp chỉ định vị phần cần đọc,
không chứng minh tương đương ngữ nghĩa hoặc tương đương số học.

Đối với các bản ghi có worktree chưa sạch, mã commit không chứa toàn bộ nguồn đã
thực thi. Cần tìm snapshot, bản vá hoặc gói notebook tương ứng. Nếu không khôi
phục được, phương án rõ ràng nhất là chạy lại bộ RIFT, RIFT-Diag và No-repair từ
cùng một snapshot. Không cần chạy lại toàn bộ các đối thủ chỉ để khép câu hỏi này.

## Bán kính, độ nhạy và chi phí

Mã hiện có `radius_mode="staleness"` và `radius_mode="constant"`. Nhóm `delay`
đã khai báo RIFT, RIFT với bán kính cố định, RIFT-Diag và Raw trong các chế độ
phân bố dữ liệu, thời gian trả về khác nhau. Nhóm `tuning` có các mức learning
rate, nhưng chưa tương đương một khảo sát đầy đủ số bước học, số mẫu hiệu chỉnh
hoặc hạng. Không nên mở rộng toàn bộ các trục cùng lúc: trước hết kiểm tra bán
kính theo trễ và chi phí của RIFT so với RIFT-Diag, No-repair và Raw.

Các báo cáo 3B đã có thời gian và VRAM mô tả. Trước khi dùng để kết luận hiệu quả
tính toán, cần kiểm tra GPU, phiên bản thư viện, mức song song và việc số đo có
bao gồm tải mô hình hay đánh giá cuối hay không. Thời gian từ các máy khác nhau
vẫn hữu ích để dự trù, nhưng không thay thế phép đo chi phí ghép cặp.

## Thứ tự thực hiện

Hoàn thiện hình và thư mục tham khảo trước vì không cần thêm kết quả. Đồng thời
rà nguồn của No-repair và chuẩn bị đối chứng chỉ học ở máy chủ. Sau khi đóng băng
giao thức, chạy phần còn thiếu trên GPU, giữ riêng nhóm kiểm tra độ nhạy với nhóm
đánh giá cuối. Chỉ cập nhật kết luận khóa luận khi các bản ghi đã được kiểm tra;
không dùng việc kiểm thử mã thành công để thay thế bằng chứng thực nghiệm.

Đợt này không sửa logic huấn luyện, không thay số liệu hoặc khởi chạy các job dài.
README mới và hình giới thiệu dùng cùng cách đặt tên trên; tài liệu lịch sử vẫn
giữ nguyên để bảo toàn dấu vết nghiên cứu.

## Kiểm tra trong đợt cập nhật

Lệnh dry-run tạo được một job QNLI ở chế độ smoke cho RIFT mà không tải mô hình
hay dữ liệu. Ba tệp `test_core_repair.py`, `test_week8_matched_controls_notebook.py`
và `test_rift_causal_study.py` có 32 kiểm thử đạt; 12 trường hợp
`real_tiny_qwen_end_to_end` được loại khỏi lần chạy này. Đây là kiểm tra mã và
giao thức, không phải chạy thêm confirmation hay chứng minh tương đương nguồn
giữa hai cohort lịch sử.

Các liên kết nội bộ trong README mới đã được kiểm tra tồn tại. Phần giới thiệu
GitHub đã cập nhật; ảnh trang chủ được xuất từ hình vector hiện có, không sửa
công thức hoặc bố cục. Không đưa khóa luận, kết quả thô hoặc khóa truy cập lên Git.
