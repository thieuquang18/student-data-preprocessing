# Báo cáo Tổng hợp và Thảo luận

## Câu hỏi Nghiên cứu

Phần A khảo sát liệu dữ liệu bất động sản có tuân theo phân phối chuẩn hay không, cơ chế dữ liệu thiếu có phù hợp với giả định MCAR không, và những chiến lược tiền xử lý nào mang lại hiệu quả cho bài toán phân loại tình trạng tin đăng (`status`). Phần B nghiên cứu cách thức các bước làm sạch văn bản làm thay đổi kích thước từ vựng và độ dài tài liệu, đồng thời so sánh các biểu diễn thưa (sparse) và ngữ nghĩa (semantic) trong việc phân tách các lớp cảm xúc.

## Phạm vi và Tình trạng Thực nghiệm

**MSSV: 24127114.**\
**Sinh viên: THIỀU QUANG.**

Cả hai bộ dữ liệu đều được thu thập thông qua Kaggle. Dữ liệu bất động sản được ghi nhận nguồn gốc từ Realtor.com, và bộ dữ liệu đánh giá trích dẫn nguồn Amazon Reviews từ McAuley Lab. Seed lấy mẫu và mã kiểm tra SHA-256 được lưu trữ trong `data/processed/provenance.json`. Kết quả thực thi trong các notebook đã được lưu đầy đủ; các notebook Phần A và Phần B được thực thi lại vào ngày 22 tháng 10 năm 2026.

**Tính tái lập (Reproducibility):** Cả ba notebook đều gọi `scripts/prepare_data.py` thông qua hàm `ensure_data()`. Nếu thiếu dữ liệu mẫu, pipeline sẽ tải dữ liệu Kaggle, rút mẫu có khả năng tái lập và ghi lại hồ sơ nguồn gốc (provenance). Các kết quả dưới đây phản ánh trực tiếp output hiện lưu trong các notebook. Thực nghiệm Sentence Transformer được báo cáo riêng sau khi chạy thực tế.

## Lựa chọn và Mô tả Bộ dữ liệu

| Phần | Bộ dữ liệu và nguồn | Số dòng nguồn đã quét | Mẫu phân tích | Cột thuộc tính | Lý do lựa chọn |
| --- | --- | ---: | ---: | ---: | --- |
| A — dữ liệu bảng | [USA Real Estate Dataset trên Kaggle](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset); người đăng trích nguồn tin đăng từ Realtor.com | 2.226.382 | 30.000 | **12 cột nguồn**; `status` là nhãn phân loại và 11 cột còn lại là các đặc trưng đầu vào tiềm năng | Dữ liệu quy mô lớn với các trường số, phân loại/mã địa lý và ngày tháng; 5 cột có tỷ lệ khuyết trên 5%. Thích hợp cho EDA, kiểm định MCAR, điền khuyết, phát hiện ngoại lai, scaling, mã hóa, chọn đặc trưng và phân loại tình trạng tin đăng. |
| B — văn bản | [Amazon Fashion 800k+ User Reviews trên Kaggle](https://www.kaggle.com/datasets/fawadhossaini1415/amazon-fashion-800k-user-reviews-dataset); trang Kaggle dẫn nguồn Amazon Reviews ’23 từ McAuley Lab | 867.310 | 24.000 đánh giá sau khi chuẩn bị, lọc và loại bỏ trùng lặp | **12 cột trong mẫu đã chuẩn bị**: 11 trường từ Kaggle cùng cột `label` được chuẩn hóa bởi pipeline | Hơn 10.000 đánh giá văn bản thực tế, trường `text` phục vụ phân tích từ vựng và độ dài, cùng 3 lớp: `negative`, `neutral` và `positive`. Thích hợp để so sánh làm sạch, tách từ (tokenization), loại stop-words, stemming/lemmatization, cùng các chỉ số phân loại/phân cụm với TF-IDF, Word2Vec và Sentence Transformer. |

**Các cột thuộc tính Phần A:** `brokered_by`, `status`, `price`, `bed`, `bath`, `acre_lot`, `street`, `city`, `state`, `zip_code`, `house_size`, và `prev_sold_date`. Trong đó `status` là nhãn mục tiêu; các trường địa chỉ và định danh cần được xử lý cẩn trọng khi lựa chọn đặc trưng.

**Các cột thuộc tính Phần B trong mẫu đã chuẩn bị:** `rating`, `title`, `text`, `images`, `asin`, `parent_asin`, `user_id`, `timestamp`, `helpful_vote`, `verified_purchases`, `target`, và `label`. Nếu có mặt, cột `target` được giữ lại và chuẩn hóa thành `label`. Nhãn cảm xúc là nhãn đại diện (proxy) suy ra từ điểm đánh giá (rating), không phải là chú giải độc lập từ con người.

### Lý do Lựa chọn Hai Bộ Dữ liệu

- **Bất động sản:** Nhiều kiểu đặc trưng cùng xuất hiện trong một bảng. Giá (`price`) và diện tích (`house_size`) là dữ liệu số; `status`, `state`, `city` và mã địa lý là dữ liệu phân loại hoặc định danh; `prev_sold_date` mang thông tin ngày tháng. Điều này minh họa rõ vì sao các loại đặc trưng khác nhau cần các phương pháp xử lý khác nhau. Tỷ lệ khuyết ở các cột `bed`, `bath`, `acre_lot`, `house_size`, và `prev_sold_date` đều vượt 5%, cho phép phân tích cơ chế MCAR và so sánh các kỹ thuật điền khuyết. Nhãn `status` phục vụ bài toán phân loại tiếp theo, trong khi các trường địa chỉ và định danh mang lại ví dụ thực tế để thảo luận về số lượng phân loại lớn (high cardinality), rò rỉ dữ liệu (data leakage) và chọn đặc trưng.
- **Đánh giá Amazon Fashion:** Các đánh giá bằng ngôn ngữ tự nhiên đi kèm với số sao đánh giá và siêu dữ liệu sản phẩm. Nguồn dữ liệu lớn có thể được lấy mẫu xuống 24.000 bản ghi nhằm duy trì khả năng tính toán trên bộ nhớ của máy tính cá nhân. Dữ liệu đánh giá hỗ trợ phân tích độ dài câu, phân phối từ, tỷ lệ TTR/định luật Zipf và tác động của các bước làm sạch. Điểm số/nhãn cung cấp 3 lớp để so sánh các bộ tokenizer và các phương pháp biểu diễn văn bản theo cùng một quy trình phân loại chuẩn hóa. Việc phân nhóm theo `parent_asin` giúp ngăn chặn hiện tượng các đánh giá của cùng một sản phẩm xuất hiện đồng thời ở cả tập huấn luyện và kiểm thử.
- **Tính khả thi và khả năng tái lập:** Cả hai bộ dữ liệu đều có sẵn công khai trên Kaggle với quy trình tải và lấy mẫu tự động. Một seed cố định được thiết lập; tên tệp, dung lượng, số dòng quét và mã băm SHA-256 đều được lưu vào `data/processed/provenance.json`. Nhờ đó, mẫu phân tích có thể được tái tạo hoàn toàn nhất quán và tách biệt rõ kết quả của đồ án với toàn bộ tập dữ liệu nguồn.

Những lý do trên giải thích sự phù hợp của các tập dữ liệu đối với câu hỏi nghiên cứu và tiêu chí đánh giá; điều này không ngụ ý rằng các mẫu đại diện hoàn hảo cho toàn bộ thị trường bất động sản hay tất cả khách hàng của Amazon.

Số lượng dòng nguồn và số lượng cột trong bảng được trích xuất từ tệp `data/processed/provenance.json` hiện tại. Chúng mô tả các tệp Kaggle đã được tải và quét, không nhất thiết là toàn bộ bản ghi mà nguồn gốc ban đầu đã xuất bản. Mô tả của Kaggle về bộ dữ liệu bất động sản có sự chênh lệch về số cột; việc kiểm tra lược đồ CSV thực tế xác định có 12 cột. Bộ dữ liệu Kaggle Amazon là bản tái phân phối/biến đổi, do đó tên các trường có thể khác biệt so với lược đồ chuẩn của McAuley Lab.

## Phần A: Phân phối và Dữ liệu Thiếu

Mẫu phân tích gồm **30.000 bản ghi và 12 cột**, được lấy mẫu từ 2.226.382 dòng nguồn. Tất cả các đặc trưng số đều bác bỏ giả định phân phối chuẩn theo kiểm định D'Agostino–Pearson (p < 0.05). Độ lệch (skewness) của `price`, `acre_lot`, và `house_size` lần lượt xấp xỉ **84.26, 87.13, và 76.26**, cho thấy đuôi phân phối lệch phải rất dài. Việc chuẩn hóa Z-score tuyến tính không loại bỏ được độ lệch này, do đó QuantileTransformer được xem xét khi sử dụng các mô hình tuyến tính.

| Đặc trưng | Tỷ lệ thiếu (%) | Ghi chú |
| --- | ---: | --- |
| `price` | 0.07 | Một vài giá trị cực đoan; mức giá tối đa là 281.5 triệu USD |
| `bed` | 21.64 | Phân phối lệch; số lượng phòng ngủ tối đa là 55 |
| `bath` | 23.08 | Phân phối lệch; độ lệch skewness khoảng 2.76 |
| `acre_lot` | 14.77 | Chứa các lô đất diện tích rất lớn |
| `house_size` | 25.54 | Phân phối lệch phải mạnh |
| `prev_sold_date` | 33.36 | Trường ngày tháng, không phải là thước đo số học liên tục |

Biểu đồ nhiệt Pearson và Spearman cho 5 đặc trưng số cho thấy không có cặp biến nào vượt ngưỡng |r| > 0.9, chứng minh không có hiện tượng đa cộng tuyến nghiêm trọng theo ngưỡng đã chọn. Kiểm định Little's MCAR trên 5.000 dòng cho kết quả **χ² ≈ 573.25, df=47, p ≈ 1.30×10⁻⁹¹**, qua đó bác bỏ giả thiết MCAR. Kết quả này chưa đủ để khẳng định cơ chế là MAR hay MNAR; giá trị thiếu ở `prev_sold_date` nhiều khả năng gắn liền với quy trình giao dịch và lịch sử niêm yết của bất động sản.

## Phần A: Các Chiến lược Tiền xử lý

**Điền khuyết (Imputation).** Trên 4.000 dòng huấn luyện được áp dụng thêm mặt nạ thiếu nhân tạo 10% trên các giá trị quan sát được, KNN với k=10 đạt NRMSE thấp nhất (**0.6993**), theo sau là KNN k=5 (0.7042), KNN k=3 (0.7152), Mean (0.7607), Median (0.7895), Mode (0.7921), và MICE (0.9899). KNN k=10 cho kết quả tốt nhất chỉ trong thực nghiệm MCAR nhân tạo này; kết luận này không nên khái quát hóa cho cơ chế MAR/MNAR tự nhiên. MICE phát ra cảnh báo `ConvergenceWarning`: tham số `max_iter` hiện tại chưa thỏa mãn điều kiện dừng sớm. Điểm số 0.9899 do đó là baseline chưa hội tụ; cần tăng `max_iter` khi muốn đánh giá công bằng hơn về MICE.

**Ngoại lai (Outliers).** Trên cùng 3.000 dòng, phương pháp IQR đánh dấu **886 điểm (29.53%)**, Z-score đánh dấu **71 điểm (2.37%)**, và Isolation Forest phát hiện 30/150/300 quan sát ở các mức contamination 0.01/0.05/0.10. LOF phát hiện 150 quan sát ở cả 3 kích thước lân cận với contamination đặt ở 0.05; DBSCAN đánh dấu 216 điểm (7.20%). Độ tương đồng Jaccard giữa IQR và Z-score chỉ đạt **0.080**, phản ánh định nghĩa ngoại lai rất khác nhau giữa hai phương pháp. Việc loại bỏ các dòng bị IQR gắn cờ làm thay đổi đáng kể phân phối của `acre_lot` trong kiểm định KS (p ≈ 1.29×10⁻³⁴). Những bất động sản giá trị cao hoặc diện tích lớn vẫn là các dữ liệu thực tế hợp lệ, do đó không nên loại bỏ tự động một cách máy móc.

**Chuẩn hóa tỉ lệ (Scaling).** Đối với `price`, độ lệch sau khi áp dụng Min-Max, Z-score, và Robust scaling vẫn giữ nguyên xấp xỉ 38.28 trong thực nghiệm 5.000 dòng. Quantile Uniform giảm độ lệch về gần 0; Quantile Normal đưa độ lệch về xấp xỉ −0.0385. Các phép biến đổi tuyến tính do đó không khắc phục được phân phối lệch, tuy nhiên điều này không có nghĩa là mọi đặc trưng đều bắt buộc phải ép về phân phối chuẩn. Kiểm định Levene theo `status` được dùng để khảo sát tính đồng nhất phương sai giữa các nhóm.

**Mã hóa (Encoding).** Đối với đặc trưng phân loại có số lượng nhóm lớn, One-Hot tạo ra 24 đặc trưng; Ordinal, Frequency, và OOF Target encoding tạo ra 1 đặc trưng mỗi loại; Binary encoding tạo ra 14 đặc trưng. Target encoding sử dụng kỹ thuật out-of-fold trên tập huấn luyện để giảm thiểu rò rỉ nhãn (label leakage). Phân tích PCA trên các ma trận mã hóa cho thấy tỷ lệ phương sai giải thích PC1/top-3 lần lượt là **0.540/0.717** đối với One-Hot và **0.118/0.275** đối với Binary; các phương pháp mã hóa 1 chiều có tỷ lệ mặc định là 1.0. Giá trị VIF lớn nhất khi kết hợp với `price` và `bed` là 36.63 đối với One-Hot, 1.03 đối với Ordinal, 1.03 đối với Frequency, 1.03 đối với OOF Target, và 1.07 đối với Binary. VIF phụ thuộc vào cấu trúc đặc trưng đi kèm; trong mẫu chẩn đoán này, One-Hot có mối liên hệ mạnh với các đặc trưng số.

**Lựa chọn đặc trưng và kiểm định chéo (Feature selection and cross-validation).** Mutual Information xếp hạng cao cho `state` và các chỉ báo thiếu dữ liệu của `bath` và `acre_lot`. Bảng xếp hạng đặc trưng mang tính khám phá đạt CV macro-F1 là **0.7207** khi dùng cả 14 đặc trưng, nhưng kết quả này có thể mang tính lạc quan vì các bước điền khuyết, mã hóa và chuẩn hóa đã được fit trước khi chia fold. Trong pipeline chặt chẽ (strict pipeline), toàn bộ các phép biến đổi và chọn lọc đều được fit hoàn toàn bên trong từng fold; khi đó CV macro-F1 lần lượt đạt **0.3703**, **0.4035**, và **0.4224** cho k=5, 10, và 20. Cần ưu tiên các kết quả từ pipeline chặt chẽ; không xem điểm số khám phá ban đầu là ước lượng cuối cùng.

**Mất cân bằng lớp (nâng cao).** Nhãn `ready_to_build` chỉ chiếm khoảng 1.23% dữ liệu huấn luyện. Kỹ thuật tái lấy mẫu (resampling) chỉ áp dụng riêng cho tập train; phân phối của tập test được giữ nguyên bản. Bảng dưới đây báo cáo Precision, Recall, macro-F1, và AUC-ROC đa lớp OvR từ notebook:

| Phương pháp | Macro Precision | Macro Recall | Macro-F1 | AUC-ROC |
| --- | ---: | ---: | ---: | ---: |
| Không áp dụng | 0.7238 | 0.6964 | 0.6755 | 0.7815 |
| SMOTE | 0.7324 | 0.7467 | 0.7310 | 0.7811 |
| ADASYN | 0.7311 | 0.7440 | 0.7213 | 0.7803 |
| Undersampling | 0.6846 | 0.7417 | 0.7050 | 0.7745 |

SMOTE đạt macro-F1 cao nhất trong 4 cấu hình này, trong khi AUC-ROC duy trì tương đương baseline. Cần lưu ý SMOTE tạo ra các mẫu huấn luyện tổng hợp (synthetic); nó không thay thế cho việc thu thập thêm dữ liệu thực tế.

## Phần B: Văn bản và Biểu diễn Đặc trưng

**Mẫu đánh giá (Review sample).** Mẫu 24.000 đánh giá bao gồm 9.692 nhãn tiêu cực (negative), 4.909 nhãn trung tính (neutral), và 9.399 nhãn tích cực (positive). Độ dài từ trung vị lần lượt là 20, 22, và 18 từ. Các kiểm định Mann–Whitney U từng cặp vẫn giữ mức ý nghĩa thống kê sau khi hiệu chỉnh Holm, nhưng kích thước hiệu ứng rank-biserial tuyệt đối chỉ đạt khoảng 0.055–0.120: các khác biệt có ý nghĩa thống kê nhưng kích thước hiệu ứng thực tế là nhỏ. Giá trị TTR lần lượt là 0.0339, 0.0436, và 0.0355. Vì TTR phụ thuộc vào quy mô kho ngữ liệu, chỉ số này không chứng minh rằng lớp trung tính có vốn từ vựng phong phú hơn. Đường khớp định luật Zipf có hệ số góc −1.587 và R² ≈ 0.978 trong khoảng log-log được khớp.

**Quy trình chuẩn hóa (Normalization pipeline).** Chuyển chữ thường và loại bỏ HTML/URLs/mentions ít ảnh hưởng đến kích thước từ vựng trong mẫu này. Việc loại bỏ ký tự đặc biệt và chữ số **làm tăng số lượng token duy nhất lên xấp xỉ 1.37%**, do một số chuỗi ký tự bị tách thành nhiều token riêng biệt. Do đó, việc giảm bớt kích thước từ vựng không phải lúc nào cũng là thước đo chất lượng của tiền xử lý. Việc bảo toàn các từ phủ định (negation) đóng vai trò quan trọng đối với bài toán phân loại cảm xúc.

| Tokenizer | Kích thước từ vựng tập train | Tỷ lệ OOV tập test | Trung bình số token |
| --- | ---: | ---: | ---: |
| Word-NLTK | 13.782 | 1.14% | 31.06 |
| Sentence | 50.780 | 93.74% | 2.77 |
| Character | 28 | 0% | 153.81 |
| BPE | 8.000 | 0% | 32.25 |

Tỷ lệ OOV ở cấp câu ở mức rất cao do toàn bộ một câu hiếm khi lặp lại nguyên vẹn; điều này không đồng nghĩa với việc tokenizer câu là kém chất lượng. Bốn bộ tokenizer đo lường trên các đơn vị hoàn toàn khác nhau. BPE được huấn luyện trên tập train để tránh hiện tượng học trước từ vựng từ tập kiểm thử.

**Stop words và biến đổi dạng từ.** Điểm macro-F1 của Naive Bayes **giảm từ 0.6305 xuống 0.6119** sau khi loại bỏ stop words (các từ mang ý nghĩa phủ định được giữ lại). Điểm CV F1 5-fold của Logistic Regression xấp xỉ 0.6116 đối với Identity, 0.6108 đối với Snowball, 0.6104 đối với Porter, và 0.6090 đối với WordNet. Mức chênh lệch chỉ vài phần nghìn không đủ để chứng minh tính hiệu quả vượt trội của các phép stemming hay lemmatization.

**Biểu diễn và độ phân tách lớp (Representations and class separation).** TF-IDF có 5.604 đặc trưng unigram, 10.000 đặc trưng bigram, và 12.000 đặc trưng trigram; Word2Vec trung bình có 100 chiều. Độ thưa (sparsity) của TF-IDF khoảng 0.9960–0.9968, so với mức xấp xỉ 0.0011 của Word2Vec trung bình. Điểm silhouette cao nhất trong bảng biểu diễn chỉ đạt khoảng **0.00146** (TF-IDF 3-gram); Word2Vec trung bình xấp xỉ −0.0101. Những biểu diễn này không tạo ra các cụm phân tách rõ ràng cho các nhãn cảm xúc. Độ tương đồng cosine giữa các cặp cùng nhãn và khác nhãn của TF-IDF 3-gram gần như tương đương (0.02091/0.02126). Không nên chỉ suy đoán hiệu năng phân loại dựa trên biểu đồ trực quan hóa t-SNE.

**Sentence Transformer:** Mô hình `all-MiniLM-L6-v2` được thực thi trên cùng tập con 3.000 đánh giá: K-Means silhouette đạt **0.0648**, Linear SVM 5-fold macro-F1 đạt **0.5488** (độ lệch chuẩn **0.0183**). TF-IDF trên cùng tập con này đạt silhouette **0.0129** và macro-F1 **0.5746** (độ lệch chuẩn **0.0056**). Vector nhúng có hệ số silhouette cao hơn, trong khi TF-IDF đạt F1 phân loại cao hơn trong thực nghiệm này. Nguồn Kaggle trích dẫn dữ liệu Amazon Reviews 2023 của McAuley Lab; các nhãn dựa trên số sao/target được tái phân phối và có thể không hoàn toàn khớp với cảm xúc thực tế biểu đạt trong văn bản.

## Giới hạn và Khả năng Tái lập

UMAP sử dụng một `random_state` cố định nhằm đảm bảo tính tái lập; thư viện phát cảnh báo rằng việc cố định seed buộc phải thực thi tuần tự (`n_jobs=1`). Đây là cảnh báo về tính song song, không phải lỗi và không làm dừng tiến trình của notebook. Dữ liệu do người dùng đăng tải và được tái phân phối qua Kaggle, do đó có thể tồn tại trùng lặp, sai sót, độ lệch chọn mẫu và khoảng thời gian thu thập không đồng nhất. Mẫu phân tích sử dụng seed ngẫu nhiên cố định nhưng không đại diện hoàn hảo cho toàn thể tổng thể. Trong Phần B, điểm sao là nhãn cảm xúc đại diện (proxy), không phải là chú giải con người trực tiếp; việc loại bỏ trùng lặp và chia tách nhóm theo sản phẩm giúp giảm thiểu rò rỉ dữ liệu. Dữ liệu kiểm thử tuyệt đối không được sử dụng để điều chỉnh siêu tham số.

## Tài liệu Tham khảo

1. HCMUS, [Data Preprocessing Project](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/).
2. Kaggle, [USA Real Estate Dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset); nguồn dữ liệu công bố bởi tác giả tải lên: Realtor.com.
3. Kaggle, [Amazon Fashion User Reviews](https://www.kaggle.com/datasets/fawadhossaini1415/amazon-fashion-800k-user-reviews-dataset).
4. Hou, Y. et al. (2024), [Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952); [McAuley Lab data](https://amazon-reviews-2023.github.io/main.html).

## Học sâu với PyTorch

Nhằm đáp ứng yêu cầu thực hiện mô hình học sâu, Phần B tích hợp bộ phân loại cảm xúc PyTorch BiLSTM. Lớp embedding và mạng LSTM hai chiều được huấn luyện từ đầu (from scratch) trong 3 epoch với tối ưu hóa Adam và hàm mất mát cross-entropy. Bộ từ vựng được xây dựng từ mẫu có seed gồm 6.000 đánh giá huấn luyện, và chuỗi được giới hạn ở 120 token. Đánh giá sử dụng tập kiểm thử phân tách theo nhóm sản phẩm ban đầu gồm 4.839 đánh giá, tránh rò rỉ thông tin sản phẩm giữa tập huấn luyện và kiểm thử.

| Chỉ số | Kết quả |
| --- | ---: |
| Training loss, epoch 1 | 1.0466 |
| Training loss, epoch 2 | 0.9546 |
| Training loss, epoch 3 | 0.8705 |
| Test accuracy | 0.6072 |
| Test macro-F1 | 0.4641 |

Điểm F1 theo từng lớp trên tập test: 0.6620 đối với tiêu cực (negative), 0.0423 đối với trung tính (neutral), và 0.6881 đối với tích cực (positive). Mô hình gần như bỏ sót lớp trung tính (recall 0.0225), do đó chỉ số accuracy không phản ánh được hiệu năng cân bằng giữa các lớp. Điểm macro-F1 và các chỉ số theo từng lớp cung cấp cái nhìn xác thực hơn. Đây là mô hình học sâu cơ bản (baseline); kết quả này không nhằm khẳng định BiLSTM vượt trội hơn các mô hình baseline TF-IDF. Mô hình được chạy trên CPU với PyTorch và seed 20261021.
