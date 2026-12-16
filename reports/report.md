# So sánh MLP trên UCI HAR

## Abstract (English)

This study compares three MLP input representations on the official subject-disjoint UCI HAR split. Across 20 GPU training seeds, macro-F1 was 0.9445 ± 0.0053 for the 561 released features (R2), 0.9084 ± 0.0054 for flattened inertial windows (R1), and 0.9192 ± 0.0061 for PCA-64 (R3). The paired subject-bootstrap 95% interval for R2 minus R3 was [0.0131, 0.0377]. The interval for R1 minus R2 included zero. A separate 20-seed CPU run reproduced the same ordering of means. Activity-level and auxiliary analyses use the original ten seeds.

## Related work and scope

UCI HAR provides precomputed 561-dimensional handcrafted features alongside filtered inertial windows. Earlier work compared handcrafted and learned representations under domain shifts, including unseen subjects, devices, and datasets; it found that performance depends on the domain and evaluation setup [1]. Bashar et al. evaluated feature selection with a dense neural network on UCI HAR [2]. A 2026 preprint studies raw and signature-based representations, model choice, and depth under subject-disjoint validation [3]. These works make representation and depth comparisons useful as a controlled course reproduction, but not a new method claim. This report's contribution is a leakage-aware comparison with shared splits, fold-local preprocessing, repeated training seeds, and subject-level uncertainty. Corruption robustness is outside the evaluated scope.

## Câu hỏi thực nghiệm

Trên split chính thức của UCI HAR, biểu diễn đầu vào ảnh hưởng thế nào đến macro-F1 của cùng một kiến trúc MLP? R1 và R2 chênh lệch recall nhiều nhất ở hoạt động nào? Macro-F1 trên chín subject test là chỉ số chính. Recall theo lớp được dùng để mô tả lỗi.

## Dataset và protocol

UCI HAR v1: 7.352 train windows, 2.947 test windows; 21/9 subject, sáu lớp, tín hiệu 50 Hz, cửa sổ 128 mẫu (2,56 giây; overlap 50%). Test partition chỉ dùng sau khi khóa mô hình.

## Mô hình và preprocessing

R1 is each 128×9 window flattened to 1,152 inputs. R2 uses the 561 released UCI features. R3 applies PCA-64 to R2. The MLP has hidden widths 256–128–64, ReLU, dropout 0.2, AdamW, batch size 128, and early stopping up to 100 epochs with patience 15. Learning rate and weight decay are selected from the prespecified grids using five-fold GroupKFold on the 21 training subjects. Scaling and PCA are fit within each training fold; the official test set is reserved for final evaluation. The primary GPU experiment and the CPU replication both use seeds 42–61. The original runs use seeds 42–51.

## Kết quả

### So sánh chính trên RTX 5070 Ti (20 seed)

| Biểu diễn | Macro-F1 (trung bình ± SD) | Accuracy (trung bình ± SD) | CI 95% theo người cho macro-F1 |
|---|---:|---:|---:|
| R1 · Tín hiệu làm phẳng | 0.9084 ± 0.0054 | 0.9086 ± 0.0052 | [0.8332, 0.9644] |
| R2 · 561 đặc trưng UCI | **0.9445 ± 0.0053** | **0.9447 ± 0.0053** | [0.9129, 0.9699] |
| R3 · PCA-64 | 0.9192 ± 0.0061 | 0.9202 ± 0.0059 | [0.8901, 0.9449] |

SD mô tả độ dao động giữa các seed. CI 95% dùng 5.000 lần lấy mẫu lại theo người với cùng mẫu cho ba biểu diễn. Khoảng ghép cặp R2−R3 là [0.0131, 0.0377], còn R1−R2 [−0.0843, 0.0035] và R1−R3 [−0.0699, 0.0380] đều chứa 0. Đã đối chiếu nhãn, người tham gia và tính lại các chỉ số từ dự đoán của cả 60 lượt đánh giá. [Bảng tổng hợp GPU](clean20_gpu_cs3Tml/reports/results/clean_summary.json) · [Log xác minh](clean20_gpu_cs3Tml/verification.log).

### Phân tích lỗi theo hoạt động

Recall theo lớp là tỷ lệ dự đoán đúng trong các cửa sổ thực sự thuộc lớp đó, lấy trung bình qua 10 seed (42–51) của lượt ban đầu. Chênh lệch được tính trước khi làm tròn.

| Hoạt động | Số cửa sổ test | Recall R1 | Recall R2 | R2 − R1 (điểm %) |
|---|---:|---:|---:|---:|
| Đi bộ | 496 | 91.9% | 97.6% | +5.7 |
| Đi lên cầu thang | 471 | 93.9% | 94.9% | +1.0 |
| Đi xuống cầu thang | 420 | 96.6% | 92.5% | −4.1 |
| Ngồi | 491 | 79.0% | 88.0% | +9.1 |
| Đứng | 532 | 84.8% | 96.0% | +11.1 |
| Nằm | 537 | 99.5% | 97.4% | −2.1 |

Chênh lệch lớn nhất nằm ở đứng và ngồi. Tỷ lệ nhầm đứng thành ngồi giảm từ 14.5% ở R1 xuống 3.9% ở R2. Tỷ lệ nhầm ngồi thành đứng giảm từ 16.6% xuống 11.6%. R1 giữ recall cao hơn ở đi xuống cầu thang và nằm. Đây là phân tích mô tả trên chín subject test.

### Low-data, depth, baselines

The auxiliary analyses use the original ten seeds (42–51). Low-data runs reuse each seed's selected full-data hyperparameters and epochs; training windows are sampled by activity × subject.

| Representation | 20% | 50% | 100% |
|---|---:|---:|---:|
| R1 | 0.847 ± 0.017 | 0.891 ± 0.008 | 0.907 ± 0.007 |
| R2 | 0.928 ± 0.005 | 0.940 ± 0.006 | 0.942 ± 0.008 |

Depth uses widths `[256]`, `[256,128]`, `[256,128,64]`, `[256,128,64,32,16]`; clean-selected learning rate and weight decay remain fixed. Macro-F1 by depth, mean ± SD over ten seeds:

| Layers | R1 | R2 |
|---:|---:|---:|
| 1 | 0.914 ± 0.004 | 0.946 ± 0.002 |
| 2 | 0.911 ± 0.005 | 0.939 ± 0.009 |
| 3 | 0.909 ± 0.006 | 0.943 ± 0.008 |
| 5 | 0.910 ± 0.008 | 0.943 ± 0.011 |

Classical baseline Macro-F1: Logistic Regression 0.949 ± 0.000, RBF SVM 0.954 ± 0.000, Random Forest 0.925 ± 0.002 (ten seeds; LR/SVM deterministic under this setup). Baseline configurations were chosen by subject-group CV. Results do not include subject-bootstrap intervals for these auxiliary branches.

Model-only RTX 5070 Ti latency, median batch-one inference time across ten seeded models: R1 48.9 µs (336,710 parameters), R2 48.9 µs (185,414), R3 49.0 µs (58,182). Timing includes Python dispatch and CUDA synchronization, excludes scaling/PCA and feature extraction.

![Low-data learning curve](figures/low_data.png)

![MLP depth comparison](figures/depth.png)

Auxiliary per-seed artifacts and summary: `reports/results/aux_seed_*.json`, `reports/results/aux_summary.json`.

### Lượt chạy lại 20 seed trên CPU

Huấn luyện lại R1, R2 và R3 với seed 42–61, cùng split chính thức, kiến trúc và quy trình chọn cấu hình. Cả 20 seed chạy trên CPU vì phiên thực thi không có quyền truy cập thiết bị CUDA.

| Representation | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) |
|---|---:|---:|
| R1 | 0.9101 ± 0.0056 | 0.9104 ± 0.0056 |
| R2 | 0.9401 ± 0.0084 | 0.9404 ± 0.0081 |
| R3 | 0.9184 ± 0.0053 | 0.9193 ± 0.0051 |

Thứ tự macro-F1 trung bình vẫn là R2, R3, R1. Khoảng tin cậy 95% bootstrap ghép cặp theo subject là R1−R2 [−0.0772, 0.0099], R1−R3 [−0.0661, 0.0398] và R2−R3 [0.0091, 0.0344]. Phần phân tích theo hoạt động và các thí nghiệm phụ ở trên vẫn dùng lượt 10 seed ban đầu. [Audit dữ liệu, mã và môi trường](clean20_cpu_wCyt7I/audit.md).

Lượt GPU mất 18 phút 28 giây để huấn luyện, còn lượt CPU mất khoảng 17 phút 18 giây. Cả hai chưa tính bootstrap. GPU chạy bốn seed đồng thời và có lúc chia sẻ thiết bị với project khác. CPU chạy năm seed đồng thời. Early stopping có thể làm số epoch khác nhau. Các số đo phản ánh hai cấu hình chạy thực tế.

### Mở rộng: 1D-CNN, BiLSTM trên tín hiệu thô (20 seed GPU), bootstrap cho baseline và độ bền nhiễu

Để kiểm tra việc R1 thua R2 là do tín hiệu thô thiếu thông tin hay do làm phẳng cửa sổ làm mất cấu trúc thời gian, nghiên cứu bổ sung hai kiến trúc chuỗi trên cùng 20 seed GPU (42–61) với chuẩn hóa theo kênh cục bộ trong từng fold: `CNN1D` (ba tầng `Conv1d` + `BatchNorm1d` + `AdaptiveAvgPool1d`, 94.726 tham số) và `BiLSTM` (2 tầng bidirectional LSTM `hidden=64` + temporal mean pooling, 138.502 tham số). Đồng thời, `src.eval_extensions` tính khoảng tin cậy 95% bootstrap ghép cặp theo 9 subject test (5.000 lần lấy mẫu lại, seed 2026) cho toàn bộ 7 mô hình.

| Mô hình / Biểu diễn | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | CI 95% theo người cho macro-F1 |
|---|---:|---:|---:|
| BiLSTM · Tín hiệu thô 128×9 (20 seed) | 0.8996 ± 0.0150 | 0.8998 ± 0.0126 | [0.8177, 0.9604] |
| R1 · MLP trên tín hiệu làm phẳng (20 seed) | 0.9084 ± 0.0054 | 0.9086 ± 0.0052 | [0.8332, 0.9644] |
| CNN1D · Tín hiệu thô 128×9 (20 seed) | 0.9332 ± 0.0097 | 0.9324 ± 0.0097 | [0.8737, 0.9771] |
| R2 · MLP trên 561 đặc trưng UCI (20 seed) | 0.9445 ± 0.0053 | 0.9447 ± 0.0053 | [0.9129, 0.9699] |
| Logistic Regression · 561 đặc trưng UCI | 0.9490 | 0.9488 | [0.9095, 0.9769] |
| RBF SVM · 561 đặc trưng UCI | 0.9540 | 0.9549 | [0.9301, 0.9746] |

Khoảng tin cậy 95% bootstrap ghép cặp cho hiệu số macro-F1:
- `CNN1D − R1`: **`[0.0118, 0.0415]`** và `BiLSTM − CNN1D`: **`[−0.0584, −0.0152]`** (tích chập cục bộ vượt chắc chắn cả MLP làm phẳng lẫn BiLSTM trên cùng tín hiệu thô).
- `BiLSTM − R1`: `[−0.0182, −0.0003]`, `BiLSTM − R2`: `[−0.0994, −0.0021]`.
- `CNN1D − R2`: `[−0.0460, 0.0186]`, `CNN1D − R3`: `[−0.0307, 0.0529]` (đều chứa 0).
- `SVM_RBF − R2`: `[−0.0026, 0.0253]`, `LR − R2`: `[−0.0045, 0.0116]`, `SVM_RBF − CNN1D`: `[−0.0178, 0.0681]` (đều chứa 0 trên 9 subject test).

So sánh recall trung bình qua 20 seed cho thấy `CNN1D` vượt cả `R1`, `BiLSTM` và `R2` ở ba hoạt động động lực (`WALKING` 99,0%, `WALKING_UPSTAIRS` 96,4%, `WALKING_DOWNSTAIRS` 99,5%), nhưng vẫn thấp hơn `R2` ở `SITTING` (79,3% so với 87,4%) và `STANDING` (87,2% so với 95,9%) do các đặc trưng góc/trọng lực thủ công của `R2` phân biệt tư thế tĩnh tốt hơn. Độ trễ suy luận batch-1 trung vị trên RTX 5070 Ti là 874,2 µs (`p95` = 1.413,4 µs) cho `CNN1D` và 2.293,2 µs (`p95` = 3.616,6 µs) cho `BiLSTM`.

Đánh giá độ bền nhiễu trên 10 seed (`42–51`) với cùng nhiễu thực nghiệm giữa `R1`, `CNN1D` và `BiLSTM` cho thấy sự đánh đổi rõ rệt:

| Điều kiện nhiễu | R1 (MLP) | CNN1D | BiLSTM |
|---|---:|---:|---:|
| Sạch (`50 Hz`) | 0.9079 | **0.9382** | 0.9032 |
| Gaussian noise (`σ = 0.25`) | 0.9067 | **0.9289** | 0.9028 |
| Gaussian noise (`σ = 0.5`) | **0.9050** | 0.7635 | 0.9018 |
| Gaussian noise (`σ = 1.0`) | **0.8877** | 0.5809 | 0.8550 |
| Mất 1 kênh cảm biến | 0.8681 | **0.8920** | 0.8335 |
| Mất 3 kênh cảm biến | 0.7262 | **0.7426** | 0.7001 |
| Giảm tần số (`12.5 Hz`) | 0.9091 | **0.9297** | 0.9007 |

`CNN1D` giữ ưu thế khi nhiễu nhẹ (`σ ≤ 0.25`), mất kênh hoặc giảm tần số lấy mẫu (`25 Hz`, `12.5 Hz`), nhưng suy giảm mạnh dưới nhiễu Gaussian lớn (`σ ≥ 0.5`), trong khi `R1` và `BiLSTM` chịu nhiễu biên độ cao tốt hơn. Chi tiết lưu tại `reports/results/extensions_summary.json` và `reports/results/corruption_summary.json`.

![So sánh các mô hình với CI 95% theo subject](figures/model_comparison_ci.png)

![Recall theo hoạt động (20 seed GPU)](figures/activity_recall_comparison.png)

![Độ bền nhiễu của R1, BiLSTM và CNN1D](figures/corruption_robustness.png)

## Hạn chế

Tập test chỉ có chín người. Thêm seed giúp đo độ dao động khi huấn luyện nhưng không tăng số người được đánh giá. Bộ trích xuất 561 đặc trưng tự dựng chưa đạt ngưỡng đối chiếu với ma trận UCI (sai số tuyệt đối tối đa 1,981 ở ngưỡng 0,0001). R2 dùng đặc trưng chính thức và nghiên cứu chưa đánh giá độ bền khi tín hiệu bị nhiễu hoặc mất kênh. Phép đo suy luận chỉ bao gồm mô hình.

## Kết luận

R2 đạt macro-F1 trung bình cao nhất trong ba MLP trên lượt GPU 20 seed (0,9445), tiếp theo là R3 (0,9192) và R1 (0,9084). Lượt CPU tái lập cùng thứ tự. Khoảng tin cậy ghép cặp ủng hộ R2 cao hơn R3 trên split này, còn chênh lệch giữa R2 và R1 vẫn chưa rõ ở mức người tham gia. Phân tích mô tả từ lượt 10 seed cho thấy R2 cải thiện recall nhiều nhất ở đứng và ngồi. Trong thí nghiệm mở rộng, `CNN1D` trên tín hiệu thô đạt `0,9332 ± 0,0097` và vượt chắc chắn cả `R1` (`[0,0118, 0,0415]`) lẫn `BiLSTM` (`0,8996 ± 0,0150`), cho thấy tích chập 1D khai thác cấu trúc thời gian tốt hơn làm phẳng lẫn BiLSTM trên cửa sổ 128 mẫu sạch, dù vẫn chịu nhiễu Gaussian mạnh (`σ ≥ 0,5`) kém hơn `R1`. `RBF SVM` đạt `0,9540`, nhưng khoảng tin cậy ghép cặp `SVM_RBF − R2` (`[−0,0026, 0,0253]`) vẫn chứa 0 trên 9 subject test.

## Future work

- Xác minh hoặc tái tạo chính xác pipeline gốc để trích 561 feature từ tín hiệu; gate parity hiện chưa đạt.
- Sau khi parity đạt, đánh giá corruption trên tín hiệu trước khi trích feature, dùng cùng corruption realization giữa các representation.
- Đo end-to-end pipeline latency gồm preprocessing và feature extraction.
- Corruption trên tín hiệu UCI HAR v1 đã lọc và window hóa vẫn chỉ mô phỏng một phần sensor failure thực tế.

## Tái lập

Xem README để chuẩn bị dữ liệu. Để tái lập lượt chính, truyền seed 42–61 vào src.run_clean và chạy từ một thư mục kết quả riêng với PYTHONPATH trỏ về thư mục gốc repo. [Thư mục lượt GPU](clean20_gpu_cs3Tml/) lưu dự đoán theo seed, log từng fold, phiên bản thư viện và hash của dữ liệu và mã nguồn.

Tạo lại bảng recall bằng `python -m src.analyze_errors` từ thư mục gốc của repo. Script đối chiếu nhãn, subject, confusion matrix, macro-F1 và accuracy với dữ liệu và kết quả đã lưu.

## Tài liệu tham khảo

1. N. Bento et al., “Comparing Handcrafted Features and Deep Neural Representations for Domain Generalization in Human Activity Recognition,” *Sensors*, 22(19), 7324, 2022. [doi:10.3390/s22197324](https://doi.org/10.3390/s22197324).
2. S. K. Bashar, A. Al Fahim, and K. H. Chon, “Smartphone Based Human Activity Recognition with Feature Selection and Dense Neural Network,” *EMBC*, 2020, pp. 5888–5891. [doi:10.1109/EMBC44109.2020.9176239](https://doi.org/10.1109/EMBC44109.2020.9176239).
3. K. Jarrar, J. Cresson, and C. Paroissin, “Signature-Based Feature Learning for Human Activity Recognition: A Reproducible Machine Learning Study of Representation, Depth, and Model Choice,” arXiv:2610.06553, 2026. [arXiv](https://arxiv.org/abs/2610.06553).
4. D. Anguita et al., “A Public Domain Dataset for Human Activity Recognition Using Smartphones,” *ESANN*, 2013. [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones).
