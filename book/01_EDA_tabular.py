# %% [markdown]
# # Phần A Phân tích khám phá dữ liệu bảng
#
# **Bài toán:** phân tích mối quan hệ giữa thuộc tính bất động sản và tình trạng tin đăng từ dữ liệu Realtor.com, tải qua Kaggle. Các thông tin xuất hiện trong báo cáo đều tính từ `tabular_sample.csv`, được rút ngẫu nhiên (seed cố định) từ tệp gốc. Đơn vị giá là USD; diện tích nhà là square feet, diện tích đất là acre. Không dùng mã `street` hay `brokered_by` làm biến số liên tục.
#
# Nguồn dữ liệu: <https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset>. Dữ liệu thiếu thực có ý nghĩa nghiệp vụ, khác với 10% missing nhân tạo dùng ở bài thử điền khuyết.
# %%
from pathlib import Path
from typing import Any, cast
import warnings
# tqdm's optional notebook progress bar warns when ipywidgets is absent; the static book does not use it.
warnings.filterwarnings("ignore", message="IProgress not found.*")
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.rcParams["font.family"] = "DejaVu Sans"
mpl.rcParams["axes.unicode_minus"] = False
import seaborn as sns
import missingno as msno
from scipy import stats
from IPython.display import display

ROOT = Path.cwd().resolve()
if not (ROOT / "scripts" / "prepare_data.py").is_file():
    ROOT = ROOT.parent
if not (ROOT / "scripts" / "prepare_data.py").is_file():
    raise FileNotFoundError("scripts/prepare_data.py not found from notebook or project folder")
sys.path.insert(0, str(ROOT))
from scripts.prepare_data import ensure_data
ensure_data(ROOT)
from src.mcar import little_mcar_test

SEED = 20261021
df = pd.read_csv(ROOT / "data" / "processed" / "tabular_sample.csv", low_memory=False)
numeric = [c for c in ["price", "bed", "bath", "acre_lot", "house_size"] if c in df]
categorical = [c for c in ["status", "state", "city", "zip_code", "brokered_by", "street"] if c in df]
print("Kích thước mẫu:", df.shape, "Số biến số:", len(numeric), "Biến phân loại:", len(categorical))
display(df.head(5))
# %% [markdown]
# ## 1 Thống kê mô tả và rà soát chất lượng
#
# Một ID định danh dù có dạng số vẫn không phải đo lường liên tục. Kiểm tra kiểu, giá trị thiếu, trùng dòng và sự hợp lệ của các phạm vi vật lý trước khi lựa chọn phép biến đổi.
# %%
print("Kiểu dữ liệu:")
display(df.dtypes.to_frame("dtype"))
display(df[numeric].describe(percentiles=[.01, .05, .5, .95, .99]).T)
missing_table = pd.DataFrame({"missing_n": df.isna().sum(), "missing_%": (df.isna().mean() * 100).round(2),
                              "unique": df.nunique(dropna=True)})
display(missing_table.sort_values("missing_%", ascending=False))
print("Bản ghi trùng hoàn toàn:", int(df.duplicated().sum()))
print("Giá <= 0:", int(df["price"].le(0).sum()))
print("Tần suất nhãn:")
display(pd.DataFrame({"n": df["status"].value_counts(),
                      "share_%": (df["status"].value_counts(normalize=True)*100).round(2)}))
# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.countplot(data=df, x="status", order=df["status"].value_counts().index, ax=axes[0])
axes[0].tick_params(axis="x", labelrotation=25)
axes[0].set_title("Tần suất nhãn của bản gốc")
price_p99 = float(cast(Any, df["price"].quantile(.99)))
price_for_plot = df["price"].where(df["price"] > 0).dropna().clip(upper=price_p99)
sns.histplot(x=price_for_plot.to_numpy(dtype=float), bins=50, ax=axes[1])
axes[1].set_title("Phân bố giá nhà (giới hạn tại P99 để dễ quan sát)")
plt.tight_layout(); plt.show()
# %% [markdown]
# ## 2 Kiểm định phân phối chuẩn theo cỡ mẫu
#
# Giả thuyết H0: các giá trị không thiếu của biến số tuân theo phân phối chuẩn. Với \(n\leq5000\) dùng Shapiro-Wilk, ngược lại dùng D'Agostino-Pearson (`normaltest`). Dùng ngưỡng p-value 0,05; p ≥ 0,05 chỉ có nghĩa chưa có đủ bằng chứng bác bỏ H0, **không khẳng định** dữ liệu chuẩn. Phép chuẩn hóa Z-score chỉ đổi thang đo, không tự biến phân phối lệch thành chuẩn; RobustScaler chống chịu với ngoại lai tốt hơn.
# %%
normality_rows = []
for col in numeric:
    values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 8 or values.nunique() < 3:
        continue
    if len(values) <= 5000:
        stat, pvalue = stats.shapiro(values)
        method = "Shapiro-Wilk"
    else:
        stat, pvalue = stats.normaltest(values)
        method = "D'Agostino-Pearson"
    skewness = float(cast(Any, values.skew()))
    normality_rows.append({"feature": col, "n": len(values), "test": method,
                           "statistic": float(stat), "p_value": float(pvalue),
                           "reject_H0_at_0.05": bool(pvalue < .05),
                           "skew": skewness,
                           "suggested_scaling": "Robust/Quantile" if abs(skewness) > 1 else "Z-score"})
normality = pd.DataFrame(normality_rows)
display(normality)
fig, axes = plt.subplots(1, len(numeric), figsize=(4*len(numeric), 3))
for col, ax in zip(numeric, np.ravel(axes)):
    upper = float(cast(Any, df[col].quantile(.99)))
    values_for_plot = df[col].dropna().clip(upper=upper).to_numpy(dtype=float)
    sns.histplot(x=values_for_plot, kde=True, bins=35, ax=ax)
    ax.set_title(col)
plt.tight_layout(); plt.show()
# %% [markdown]
# ## 3 Tương quan Pearson và Spearman
#
# Pearson đo quan hệ tuyến tính; Spearman đo liên hệ đơn điệu dựa trên thứ hạng. Mốc \(|r|>0,9\) là cảnh báo đa cộng tuyến trong nhóm biến đo; không tự động xóa hai biến mà cần đối chiếu mục tiêu và tri thức ngành.
# %%
corr_p = df[numeric].corr(method="pearson")
corr_s = df[numeric].corr(method="spearman")
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(corr_p, vmin=-1, vmax=1, cmap="coolwarm", annot=True, ax=ax[0]); ax[0].set_title("Pearson")
sns.heatmap(corr_s, vmin=-1, vmax=1, cmap="coolwarm", annot=True, ax=ax[1]); ax[1].set_title("Spearman")
plt.tight_layout(); plt.show()
high_corr = []
for method, matrix in [("Pearson", corr_p), ("Spearman", corr_s)]:
    for i, a in enumerate(numeric):
        for b in numeric[i+1:]:
            correlation = cast(Any, matrix.loc[a, b])
            if pd.notna(correlation) and abs(correlation) > .9:
                high_corr.append({"method": method, "a": a, "b": b, "r": float(correlation)})
display(pd.DataFrame(high_corr) if high_corr else pd.DataFrame({"comment": ["Không có cặp vượt |r| > 0.9 trên mẫu"]}))
# %% [markdown]
# ## 4 Ma trận missingness và Little MCAR test
#
# Đầu tiên trực quan vị trí thiếu dữ liệu. Sau đó áp dụng Little (1988) lên các biến **liên tục** có đủ biến thiên; đây là kiểm định xấp xỉ chi-square với giả định Gaussian đa biến và ước lượng EM. Không áp dụng cho `status`, `city` hay mã định danh. Nếu p nhỏ hơn 0,05, bác bỏ MCAR; nếu không bác bỏ MCAR vẫn không chứng minh được dữ liệu là MCAR. MAR và MNAR không thể phân biệt một cách chắc chắn chỉ bằng dữ liệu quan sát. Missing theo nghiệp vụ như `prev_sold_date` nhiều khả năng liên hệ với tình trạng đã bán.
# %%
msno.matrix(df.sample(min(2000, len(df)), random_state=SEED), figsize=(14, 4))
plt.title("Missing data matrix – 2.000 dòng ngẫu nhiên"); plt.show()
msno.heatmap(df.sample(min(5000, len(df)), random_state=SEED), figsize=(10, 5))
plt.title("Tương quan giữa các chỉ báo thiếu"); plt.show()

test_cols = [c for c in numeric if df[c].notna().sum() > 500 and df[c].nunique() > 5]
MCAR_SUBSET = df[test_cols].replace([np.inf, -np.inf], np.nan).sample(min(5000, len(df)), random_state=SEED)
try:
    mcar_result = little_mcar_test(MCAR_SUBSET)
    display(pd.DataFrame([mcar_result]))
    print("Nhận định MCAR:", "Bác bỏ MCAR ở mức 5%" if mcar_result["p_value"] < .05 else "Chưa đủ bằng chứng bác bỏ MCAR")
except ValueError as e:
    mcar_result = {"error": str(e)}
    print("Không đủ cấu trúc missing cho Little MCAR:", e)
# %% [markdown]
# ## 5 Phân tích kết quả EDA
#
# Mẫu gồm 30.000 bản ghi, 12 cột. Cả năm biến số đều bác bỏ giả thuyết phân phối chuẩn;
# giá (`price`), diện tích đất (`acre_lot`) và diện tích nhà (`house_size`) lệch phải mạnh.
# Do đó, khi đưa chúng vào mô hình tuyến tính, cần thử Quantile/Robust thay vì mặc định
# Z-score sẽ sửa được phân phối. Không có cặp biến số vượt ngưỡng |r| > 0,9 ở Pearson
# hoặc Spearman, dù điều này không loại trừ mọi dạng phụ thuộc phi tuyến.
#
# Các cột thiếu nhiều gồm `bed` (21,64%), `bath` (23,08%), `acre_lot` (14,77%),
# `house_size` (25,54%) và `prev_sold_date` (33,36%). Little MCAR test bác bỏ MCAR
# (χ² ≈ 573,25; df=47; p≈1,30×10⁻⁹¹). Bác bỏ MCAR không tự động suy ra MAR/MNAR.
# Xem báo cáo tổng hợp trong `report.md` để có diễn giải và giới hạn phương pháp.
