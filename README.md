# Đồ án 2 Tiền xử lý dữ liệu

## 📖 Jupyter Book trực tuyến
LInk : (https://thieuquang18.github.io/student-data-preprocessing/)**
**[🌐 XEM JUPYTER BOOK TRÊN GITHUB PAGES](https://thieuquang18.github.io/student-data-preprocessing/)**

Đồ án được xây dựng bằng **Jupyter Book + MyST Markdown (MyST-NB)**, kết hợp notebook Python, báo cáo, bảng số liệu và biểu đồ thực nghiệm.

| Nội dung | Liên kết |
| --- | --- |
| Trang chủ | [Mở Jupyter Book](https://thieuquang18.github.io/student-data-preprocessing/) |
| EDA dữ liệu bảng | [Chương 1](https://thieuquang18.github.io/student-data-preprocessing/01_EDA_tabular.html) |
| Tiền xử lý dữ liệu bảng | [Chương 2](https://thieuquang18.github.io/student-data-preprocessing/02_preprocessing_tabular.html) |
| Tiền xử lý văn bản | [Chương 3](https://thieuquang18.github.io/student-data-preprocessing/03_text_preprocessing.html) |
| Báo cáo tổng hợp | [Đọc báo cáo](https://thieuquang18.github.io/student-data-preprocessing/report.html) |

Website được build và triển khai tự động bằng GitHub Actions khi cập nhật nhánh `main`.

**MSSV:** 24127114    **Họ và tên:** THIỀU QUANG.

**Lựa chọn:** Phần A — dữ liệu bảng (*USA Real Estate Dataset*); Phần B — dữ liệu văn bản (*Amazon Fashion User Reviews*). Tất cả dữ liệu gốc đều tải từ Kaggle. Không tự tạo bản ghi giả để thay thế dữ liệu thật; chỉ tạo **mặt nạ giá trị thiếu nhân tạo 10%** theo đúng yêu cầu thí nghiệm điền khuyết của đề.

## Nguồn gốc có thể kiểm tra

| Phần | Dữ liệu Kaggle | Nguồn dữ liệu gốc được công bố | Nội dung |
| --- | --- | --- | --- |
| A | [USA Real Estate Dataset](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset) | [Realtor.com](https://www.realtor.com/), được người đăng Kaggle ghi rõ trong mục Acknowledgements | 2.226.382 tin bất động sản, 12 trường theo danh sách trường của nhà phát hành (mô tả Kaggle ghi nhầm 10 cột) |
| B | [Amazon Fashion 800k+ User Reviews](https://www.kaggle.com/datasets/fawadhossaini1415/amazon-fashion-800k-user-reviews-dataset) | [McAuley Lab Amazon Reviews 2023](https://amazon-reviews-2023.github.io/main.html), nghiên cứu [Hou et al., 2024](https://arxiv.org/abs/2403.03952) | Văn bản đánh giá thật, điểm sao và nhãn cảm xúc. Người tải lên Kaggle có cân bằng lại một phần nhãn; không nhầm tỉ lệ mẫu Kaggle với tỉ lệ tự nhiên. |

Lưu ý: Kaggle là nơi tái phân phối dữ liệu; mô tả nguồn **không đồng nghĩa** chúng ta đã kiểm toán được quá trình thu thập ban đầu. Kết quả notebook cần ghi phiên bản, ngày tải và checksum SHA-256. Dữ liệu A mang tính quan sát, không suy ra quan hệ nhân quả. Nhãn cảm xúc phần B được suy từ điểm sao, không phải nhãn do người chú giải độc lập.

## Cài đặt và chạy

Yêu cầu Python 3.11 hoặc 3.12, bộ nhớ khuyến nghị từ 8 GB, Internet để tải dữ liệu và tài nguyên NLTK. Không đưa tệp thô lên GitHub.

**Windows PowerShell - Python 3.11 he thong:**

```powershell
cd D:\24127114_PreprocessingData
py -3.11 -m pip install -r requirements.txt
py -3.11 scripts/build_notebooks.py
```

Notebook da co output nen khong can chay lai. GitHub Pages
build Jupyter Book voi `execute_notebooks: off`.

**Nguồn nội dung của cuốn book là ba notebook `.ipynb`.** Script `scripts/build_notebooks.py` chỉ kiểm tra cấu trúc và cú pháp ô code, không ghi đè notebook hay xóa output. Khi chi sua Markdown, khong can chay lai mo hinh. Để tránh lỗi dọn tài nguyên `joblib/loky` trên Windows, các phép CV nhiều lần hiện dùng `n_jobs=1` và có thể chạy chậm hơn.

Nếu Kaggle yêu cầu đăng nhập, đăng nhập theo hướng dẫn chính thức của Kaggle (token lưu trong máy cá nhân; không đưa token vào repository). Tập A khoảng 179 MB dữ liệu theo metadata Kaggle; tập B khoảng 260 MB. Dung lượng khi giải nén lớn hơn. `prepare_data.py` tự động giới hạn **mẫu phân tích** A là 30.000 dòng và B là 24.000 dòng bằng thuật toán chọn mẫu xác suất cố định để tiết kiệm RAM nhưng vẫn vượt ngưỡng tối thiểu của đề; dữ liệu gốc vẫn giữ nguyên tại `data/raw/`. Mẫu là tập con từ dữ liệu thật, **không phải dữ liệu synthetic**.

Ô Sentence Transformer chạy khi đặt `RUN_BONUS=1`; notebook hiện chỉ dùng mô hình có sẵn trong cache cục bộ để tránh lỗi mạng. Nếu cần tải mô hình lần đầu, hãy tải trước trong môi trường có quyền truy cập mạng rồi thực thi lại notebook.



## Cấu trúc

```text
book/
  _config.yml, _toc.yml, index.md, report.md
  01_EDA_tabular.ipynb
  02_preprocessing_tabular.ipynb
  03_text_preprocessing.ipynb
src/mcar.py
scripts/prepare_data.py, scripts/build_notebooks.py
requirements.txt
data/raw/             # không đưa vào GitHub
data/processed/       # chi dua provenance.json len GitHub
```

Các file `.ipynb` trong `book/` là nguồn trực tiếp của nội dung và kết quả. Một số file `.py` cùng tên được giữ làm bản tham khảo cũ; chúng không được dùng để tạo hoặc ghi đè notebook.

## Đối chiếu rubric

| Nhóm | Điểm | Địa chỉ thực hiện |
| --- | ---: | --- |
| A: phân phối, Pearson/Spearman, missingno, Little MCAR | 10% | `01_EDA_tabular` |
| A: điền khuyết, ngoại lai, mã hóa, chuẩn hóa | 10% | `02_preprocessing_tabular` |
| A: ANOVA/Chi²/MI, RF/GB/RFE, PCA/t-SNE, CV F1 | 10% | `02_preprocessing_tabular` |
| B: độ dài, Mann–Whitney, word cloud, TTR, Zipf | 10% | `03_text_preprocessing` |
| B: chuẩn hóa, 4 tokenizers, OOV | 10% | `03_text_preprocessing` |
| B: BoW/TF-IDF/Word2Vec, sparsity, cosine, silhouette | 10% | `03_text_preprocessing` |
| Bổ sung | — | SMOTE/ADASYN/RUS, Sentence Transformer trong notebook |
| Code, book, README, báo cáo | 40% | Repo này, README, các notebook đã lưu output và `book/report.md` |

**Trước khi xuất bản:** kiem tra checksum, notebook va bao cao; Pages dung output da luu. Repository đã cấu hình dùng `thieuquang18/student-data-preprocessing`; sau khi đưa repository lên GitHub, bật Settings → Pages → **GitHub Actions**. Workflow `.github/workflows/pages.yml` sẽ build và triển khai book khi push lên nhánh `main`. Đường dẫn Pages dự kiến là `https://thieuquang18.github.io/student-data-preprocessing/`; chỉ nộp link sau khi trang đã mở được.

## Liêm chính và giới hạn

- Không báo cáo một p-value, RMSE hoặc F1 chưa được thực thi như kết quả thật.
- MCAR test chỉ bác bỏ/không bác bỏ MCAR; **không phân biệt được MAR với MNAR** từ dữ liệu quan sát đơn thuần.
- Tách train/test trước mọi thao tác có học tham số. Mã hóa có dùng nhãn được cross-fit trên train. Không resample test.
- Báo cáo tính bất thường của missing `prev_sold_date`: có thể do quy trình nghiệp vụ, không nên điền khuyết mù quáng.
- Dữ liệu có thể chứa đánh giá trùng lặp hoặc lời nói cá nhân; hạn chế hiển thị nguyên văn và không công bố `user_id`.
