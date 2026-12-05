# Audit lượt chạy UCI HAR 20 seed

Lượt chạy so sánh R1, R2 và R3 với cùng protocol của bài hiện tại. Seed 42–61 đều được huấn luyện lại trên CPU, với 5 tiến trình và 1 thread tính toán mỗi tiến trình. Mỗi seed chạy 60 lượt fit CV và 3 lượt fit cuối. Báo cáo 10 seed cũ được giữ riêng. Phiên thực thi không có CUDA khả dụng.

## Kiểm tra đã thực hiện

- Split train/test có đúng 7.352/2.947 cửa sổ và 21/9 subject. Không có subject chung giữa hai split. Tín hiệu có dạng 128×9, feature có 561 cột và các giá trị đều hữu hạn. Nhãn đủ sáu lớp ở mỗi split.
- Cả 5 fold đều tách subject và có đủ sáu lớp ở cả hai phía. Scaler và PCA chỉ fit trên tập con train tương ứng. Grid được chọn bằng macro-F1 validation. Test được dùng để tính điểm sau khi chọn cấu hình.
- R2 dùng feature UCI chính thức. Kết quả gate parity cũ của extractor tự dựng không đạt. Audit này không tái xác minh giá trị từng feature với bản tải độc lập. Hash trong `data.sha256` ghi lại chính xác các file local dùng cho lượt này.
- `tests.log` ghi kết quả unit test, chạy từ thư mục gốc vì một test đọc file feature bằng đường dẫn tương đối. `source.sha256` và `environment.txt` ghi mã và phiên bản thư viện.

## Phát hiện trong code

1. `summarize()` chấp nhận tập seed thiếu và dùng nhãn/subject của file đầu cho mọi file. Cần đối chiếu đủ seed 42–61, nhãn, subject và metric từ dự đoán trước khi đưa vào báo cáo.
2. `configs/protocol.json` mô tả protocol nhưng runner dùng hằng số trong code. Đổi JSON không đổi hành vi runner. Lượt này truyền seed qua CLI và dùng nguyên grid, fold và kiến trúc của runner.
3. `run_clean` ghi đè file cùng seed trong thư mục kết quả hiện hành và chỉ ghi khi hoàn thành cả ba biểu diễn. Thư mục riêng bảo vệ kết quả cũ, còn log theo seed cho biết bước cuối đã xong khi có lỗi.
4. Runner đo thời gian theo batch toàn test, có cả chuyển dữ liệu. Giá trị đó khác phép đo batch một trong `src.latency`. Lượt CPU chạy đồng thời chỉ dùng để đối chiếu điểm phân loại.
5. Các nhánh phụ và hình hiện có giả định 10 seed. Kết quả 20 seed chỉ dành cho so sánh R1/R2/R3. Số subject test vẫn là chín.

Đối chiếu bằng SHA-256 trên từng hàng tín hiệu và từng hàng feature không tìm thấy bản sao giống hệt giữa train và test. Mỗi subject test có đủ sáu hoạt động.

## Tái lập

Từ thư mục lượt chạy, đặt `PYTHONPATH` trỏ đến thư mục gốc repo. Dùng môi trường Python đã cài các thư viện trong `requirements.txt`. Chạy `python -m src.run_clean --seeds 42 ... 61` với toàn bộ số nguyên trong khoảng. Lượt thực tế chạy cùng entry point, mỗi tiến trình một seed, và đặt `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Sau đó chạy `python -c 'from src.summarize import summarize; summarize()'` và `python verify.py` trong thư mục lượt chạy.

Người dùng xác nhận RTX 5070 Ti và phép tính PyTorch CUDA hoạt động trong terminal trên máy chủ. Trong sandbox, `/dev/nvidia*` không xuất hiện và PyTorch báo CUDA không khả dụng. Runner đã dùng CPU cho lượt này.

Đối chiếu 10 seed 42–51, macro-F1 trung bình của lượt cũ và lượt CPU mới lần lượt là R1 0.9079/0.9079, R2 0.9450/0.9385 và R3 0.9182/0.9164. Thứ tự trung bình giữ nguyên. Hai lượt có thể khác cả phần cứng lẫn phiên bản thư viện, nên phép đối chiếu không cô lập riêng tác động của phần cứng.

## Xác minh cuối

Cả 20 seed hoàn thành, với 63 dòng log mỗi seed (60 fold CV và 3 đánh giá test). Bước bootstrap gốc dừng với mã 143 sau khi huấn luyện đã xong. Bảng tổng hợp được phục hồi bằng cách cộng confusion matrix từng subject theo số lần subject xuất hiện trong mỗi mẫu bootstrap, giữ nguyên seed 2026 và 5.000 lần lấy mẫu. Khoảng tin cậy trên 10 mẫu đầu khớp với hàm bootstrap gốc. `verification.log` xác nhận đủ 20 seed và đối chiếu nhãn, subject, confusion matrix, macro-F1 và accuracy của cả 60 đánh giá.
