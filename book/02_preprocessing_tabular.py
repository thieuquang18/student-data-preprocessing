# %% [markdown]
# # Phần A Tiền xử lý và đánh giá định lượng
#
# Mỗi kỹ thuật gồm giả thuyết, mã thử nghiệm, bảng chỉ số và gợi ý diễn giải. Chỉ fit biến đổi có học tham số trên train; 20% cuối dùng làm hold-out test không resampling. Các phương pháp phát hiện ngoại lai được so sánh trên cùng quan sát; loại ngoại lai không mặc nhiên là tốt khi đây là giá trị nhà thật.
# %%
from pathlib import Path
import sys
from typing import Any, cast
import warnings
# tqdm's optional notebook progress bar warns when ipywidgets is absent; the static book does not use it.
warnings.filterwarnings("ignore", message="IProgress not found.*")
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.rcParams["font.family"] = "DejaVu Sans"
mpl.rcParams["axes.unicode_minus"] = False
import seaborn as sns
from IPython.display import display
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
from sklearn.preprocessing import (StandardScaler, RobustScaler, MinMaxScaler, QuantileTransformer,
                                   OneHotEncoder, OrdinalEncoder)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.feature_selection import f_classif, chi2, mutual_info_classif, RFE, RFECV, SelectKBest, VarianceThreshold
from sklearn.metrics import (f1_score, classification_report, precision_score, recall_score,
                             roc_auc_score)
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path.cwd().resolve()
if not (ROOT / "scripts" / "prepare_data.py").is_file():
    ROOT = ROOT.parent
if not (ROOT / "scripts" / "prepare_data.py").is_file():
    raise FileNotFoundError("scripts/prepare_data.py not found from notebook or project folder")
sys.path.insert(0, str(ROOT))
from scripts.prepare_data import ensure_data
ensure_data(ROOT)
SEED = 20261021
df = pd.read_csv(ROOT / "data" / "processed" / "tabular_sample.csv", low_memory=False)
numeric = ["price", "bed", "bath", "acre_lot", "house_size"]
categorical = [c for c in ["state", "city", "zip_code", "brokered_by"] if c in df]
for col in numeric:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df[numeric] = df[numeric].replace([np.inf, -np.inf], np.nan)
for col in categorical:
    df[col] = df[col].astype("string").fillna("__MISSING__").astype(str)

# Không dùng prev_sold_date (hậu quả của status) để dự đoán status: dễ rò rỉ.
df = df[df["status"].notna()].copy()
counts = df["status"].value_counts()
df = df[df["status"].isin(counts[counts >= 100].index)]
X = df[numeric + categorical].copy()
y = df["status"].astype(str)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.20, random_state=SEED, stratify=y)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
display(y_train.value_counts(normalize=True).to_frame("train_share"))
# %% [markdown]
# ## 1 Điền khuyết bằng 7 cấu hình trên một mặt nạ MCAR 10%
#
# Chọn 4.000 dòng train để đảm bảo KNN và MICE chạy được trên máy cá nhân. Với mỗi ô quan sát được, xác suất che đi là 10%. So sánh mean, median, mode, KNN (k = 3, 5, 10), MICE qua **RMSE chuẩn hóa theo độ lệch chuẩn gốc của từng cột**. Việc chuẩn hóa thang đo trong đánh giá giúp cột `price` không áp đảo các cột còn lại. Đây là bài thử độ chính xác khi thiếu MCAR nhân tạo; không chứng minh phương pháp tốt nhất khi dữ liệu thiếu MAR/MNAR ngoài thực tế.
#
#
#
# **Giới hạn MICE:** Nếu `ConvergenceWarning` xuất hiện, IterativeImputer chưa đạt tiêu chí dừng trong `max_iter` hiện tại. NRMSE vẫn được ghi để mô tả lần chạy này nhưng chỉ là baseline chưa hội tụ; cần tăng `max_iter` và chạy lại trước khi kết luận về MICE.
# %%
study = X_train[numeric].sample(n=min(4000, len(X_train)), random_state=SEED)
reference = study.to_numpy(dtype=float)
rng = np.random.default_rng(SEED)
mask = rng.random(reference.shape) < .10
mask &= np.isfinite(reference)
masked = reference.copy()
masked[mask] = np.nan
stds = np.nanstd(reference, axis=0)
stds = np.where(stds < 1e-10, 1.0, stds)
# MICE may not meet early stopping within max_iter; treat its score as a non-converged baseline.
strategies = {
    "Mean": SimpleImputer(strategy="mean"),
    "Median": SimpleImputer(strategy="median"),
    "Mode": SimpleImputer(strategy="most_frequent"),
    "KNN k3": make_pipeline(StandardScaler(), KNNImputer(n_neighbors=3)),
    "KNN k5": make_pipeline(StandardScaler(), KNNImputer(n_neighbors=5)),
    "KNN k10": make_pipeline(StandardScaler(), KNNImputer(n_neighbors=10)),
    "MICE": make_pipeline(StandardScaler(), IterativeImputer(random_state=SEED, max_iter=12)),
}
result_imp = []
for name, estimator in strategies.items():
    reconstructed = np.asarray(cast(Any, estimator.fit_transform(masked)), dtype=float)
    if name.startswith("KNN") or name == "MICE":
        reconstructed = np.asarray(cast(Any, estimator.named_steps["standardscaler"].inverse_transform(reconstructed)), dtype=float)
    normalized_error = np.asarray((reconstructed - reference) / stds, dtype=float)
    total_rmse = float(np.sqrt(np.mean(normalized_error[mask] ** 2)))
    scores = {"method": name, "normalized_RMSE": total_rmse}
    for j, c in enumerate(numeric):
        if mask[:, j].any():
            scores[c+"_NRMSE"] = float(np.sqrt(np.mean(normalized_error[mask[:, j], j] ** 2)))
    result_imp.append(scores)
imputation_scores = pd.DataFrame(result_imp).sort_values("normalized_RMSE")
display(imputation_scores)
imputation_scores.set_index("method")["normalized_RMSE"].plot(kind="barh", title="MCAR 10% — lower NRMSE is better")
plt.xlabel("Normalized RMSE"); plt.show()
# %% [markdown]
# ## 2 Bốn họ phát hiện ngoại lai và KS test
#
# Dùng IQR (1,5 IQR), Z-score (|z| > 3), Isolation Forest với 3 mức contamination, LOF với 3 mức số hàng xóm, DBSCAN. Tất cả học trên cùng 3.000 quan sát numeric đã điền trung vị và RobustScaler. Báo cáo tỉ lệ gắn cờ, độ giao nhau Jaccard; dùng KS kiểm tra thay đổi phân phối sau lọc (không được diễn giải rằng lọc luôn cải thiện dữ liệu). Với DBSCAN, `eps` lấy từ percentile 90 của khoảng cách đến hàng xóm thứ 10, một quy tắc khởi tạo cần thảo luận độ nhạy.
# %%
odf = X_train[numeric].sample(n=min(3000, len(X_train)), random_state=SEED)
vals = SimpleImputer(strategy="median").fit_transform(odf)
scaled = RobustScaler().fit_transform(vals)
flags = {}
q1, q3 = np.percentile(scaled, [25, 75], axis=0)
flags["IQR"] = ((scaled < (q1 - 1.5*(q3-q1))) | (scaled > (q3 + 1.5*(q3-q1)))).any(axis=1)
standard = StandardScaler().fit_transform(vals)
flags["Zscore"] = (np.abs(standard) > 3).any(axis=1)
for contamination in [.01, .05, .10]:
    flags[f"IF_{contamination:g}"] = IsolationForest(contamination=contamination,
                                                       random_state=SEED, n_estimators=150).fit_predict(scaled) == -1
for neighbors in [10, 20, 50]:
    flags[f"LOF_{neighbors}"] = LocalOutlierFactor(n_neighbors=neighbors, contamination=.05).fit_predict(scaled) == -1
dist, _ = NearestNeighbors(n_neighbors=10).fit(scaled).kneighbors(scaled)
eps = max(float(np.percentile(dist[:, -1], 90)), 1e-6)
flags["DBSCAN"] = DBSCAN(eps=eps, min_samples=10).fit_predict(scaled) == -1
outlier_rates = pd.DataFrame([{"method": name, "n_outliers": int(mark.sum()),
                               "ratio_%": 100 * float(mark.mean())} for name, mark in flags.items()])
display(outlier_rates.sort_values("ratio_%"))

jaccard = pd.DataFrame(index=list(flags), columns=list(flags), dtype=float)
for a, A in flags.items():
    for b, B in flags.items():
        union = np.logical_or(A, B).sum()
        jaccard.loc[a, b] = float(np.logical_and(A, B).sum() / union) if union else 1.0
display(jaccard.round(3))
sns.heatmap(jaccard.astype(float), vmin=0, vmax=1, annot=True, cmap="Blues")
plt.title("Jaccard similarity giữa các tập ngoại lai"); plt.tight_layout(); plt.show()
ks_results = []
for name, marked in flags.items():
    retained = odf.loc[~marked]
    for col in numeric:
        origin = odf[col].dropna()
        filtered = retained[col].dropna()
        if len(filtered) > 10:
            k = cast(Any, stats.ks_2samp(origin, filtered))
            ks_results.append({"method": name, "feature": col,
                               "KS_stat": float(k.statistic), "p_value": float(k.pvalue)})
display(pd.DataFrame(ks_results))
# %% [markdown]
# ## 3 So sánh các phép scaling
#
# Các biến số có phân phối lệch hoặc ngoại lai mạnh không được giả định trở nên chuẩn chỉ vì Z-score. Min-Max, Z-score, RobustScaler và QuantileTransformer (uniform/normal) được fit trên train. Với Levene test, nhóm các giá trị theo nhãn trước và sau scaling để khảo sát tính đồng nhất phương sai; việc cùng một phép biến đổi tuyến tính cho mọi nhóm không tự giải quyết heteroscedasticity.
# %%
study_scale = X_train[numeric].sample(n=min(5000, len(X_train)), random_state=SEED)
scale_raw = SimpleImputer(strategy="median").fit_transform(study_scale)
scalers = {"MinMax": MinMaxScaler(), "Zscore": StandardScaler(),
           "Robust": RobustScaler(),
           "Quantile_uniform": QuantileTransformer(output_distribution="uniform", random_state=SEED),
           "Quantile_normal": QuantileTransformer(output_distribution="normal", random_state=SEED)}
scale_rows = []
for name, transformer in scalers.items():
    changed = transformer.fit_transform(scale_raw)
    lev = stats.levene(*[changed[y_train.loc[study_scale.index].to_numpy() == label, 0]
                         for label in y_train.unique()], center="median")
    scale_rows.append({"method": name, "price_mean": changed[:, 0].mean(),
                       "price_std": changed[:, 0].std(), "price_skew": stats.skew(changed[:, 0]),
                       "Levene_p_for_price": float(lev.pvalue)})
display(pd.DataFrame(scale_rows))
fig, axes = plt.subplots(1, len(scalers), figsize=(17, 3))
for ax, (name, transformer) in zip(axes, scalers.items()):
    frame = pd.DataFrame(transformer.transform(scale_raw), columns=numeric)
    sns.violinplot(data=frame[["price", "bed", "bath"]], inner="quart", ax=ax)
    ax.set_title(name); ax.tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.show()
# %% [markdown]
# ## 4 Mã hóa phân loại với kiểm soát target leakage
#
# One-Hot và Ordinal là baseline; Binary encoding, Frequency Encoding xử lý high-cardinality, Target Encoding cần **out-of-fold cross-fitting** trên train để không nhìn nhãn của chính bản ghi. Với mục đích so sánh đơn giản, target encoding được minh họa cho nhãn một-vs-phần-còn-lại. So sánh phương sai giải thích bằng PCA trong không gian mã hóa; tính VIF khi ghép từng cách mã hóa với hai biến số để kiểm tra đa cộng tuyến trong thiết kế đầu vào.
# %%
def frequency_encode(train_col, other_col):
    freq = train_col.value_counts(normalize=True)
    return (train_col.map(freq).fillna(0).astype(float),
            other_col.map(freq).fillna(0).astype(float))

def binary_encode(train_col, other_col):
    order = {v: i+1 for i, v in enumerate(train_col.value_counts().index)}
    nbits = int(np.ceil(np.log2(len(order) + 1)))
    def transform(s):
        values = s.map(order).fillna(0).astype(int).to_numpy()
        return np.column_stack([(values >> i) & 1 for i in range(nbits)])
    return transform(train_col), transform(other_col)

def crossfit_target_encode(col: pd.Series, target: pd.Series, folds=5, smoothing=20):
    """Train values are OOF; transform unseen test only with full train mapping."""
    event = (target == target.value_counts().index[0]).astype(float)
    oof = pd.Series(index=col.index, dtype=float)
    for tr, val in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(
        col.to_numpy().reshape(-1, 1), target.to_numpy()
    ):
        a, b = col.iloc[tr], event.iloc[tr]
        global_mean = b.mean()
        group = pd.DataFrame({"key": a.values, "target": b.values}).groupby("key")["target"].agg(["sum", "count"])
        mapping = (group["sum"] + smoothing * global_mean) / (group["count"] + smoothing)
        oof.iloc[val] = col.iloc[val].map(mapping).fillna(global_mean)
    full = pd.DataFrame({"key": col.values, "target": event.values}).groupby("key")["target"].agg(["sum", "count"])
    full_map = (full["sum"] + smoothing*event.mean()) / (full["count"]+smoothing)
    return oof, full_map, float(event.mean())

high_card_col = max(categorical, key=lambda c: X_train[c].nunique())
freq_train, freq_test = frequency_encode(X_train[high_card_col], X_test[high_card_col])
binary_train, binary_test = binary_encode(X_train[high_card_col], X_test[high_card_col])
te_train, te_mapping, global_te = crossfit_target_encode(X_train[high_card_col], y_train)
te_test = X_test[high_card_col].map(te_mapping).fillna(global_te)
ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False)
ohe_train = np.asarray(cast(Any, ohe.fit_transform(X_train[[high_card_col]])), dtype=float)
ordenc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
ordenc_train = ordenc.fit_transform(X_train[[high_card_col]])
enc_comparison = pd.DataFrame([
    {"method": "OneHot", "n_features": ohe_train.shape[1]},
    {"method": "Ordinal", "n_features": ordenc_train.shape[1]},
    {"method": "Frequency", "n_features": 1},
    {"method": "Target OOF", "n_features": 1},
    {"method": "Binary", "n_features": binary_train.shape[1]},
])
display(enc_comparison)
encoding_matrices = {
    "OneHot": ohe_train[:, 1:],  # omit reference category to avoid the dummy trap
    "Ordinal": ordenc_train,
    "Frequency": freq_train.to_numpy().reshape(-1, 1),
    "Target OOF": te_train.to_numpy().reshape(-1, 1),
    "Binary": binary_train,
}
numeric_controls = RobustScaler().fit_transform(
    SimpleImputer(strategy="median").fit_transform(X_train[numeric[:2]])
)
diagnostic_rows = []
vif_rng = np.random.default_rng(SEED)
vif_idx = vif_rng.choice(len(X_train), min(3000, len(X_train)), replace=False)
for method, encoded in encoding_matrices.items():
    encoded = np.asarray(encoded, dtype=float)
    if encoded.ndim == 1:
        encoded = encoded.reshape(-1, 1)
    encoded = encoded[:, np.std(encoded, axis=0) > 1e-12]
    components = min(3, encoded.shape[1])
    explained = PCA(n_components=components).fit(encoded).explained_variance_ratio_
    design = np.column_stack([
        np.ones(len(vif_idx)), numeric_controls[vif_idx], encoded[vif_idx]
    ])
    vif_values = [variance_inflation_factor(design, i)
                  for i in range(1, design.shape[1])]
    diagnostic_rows.append({
        "method": method,
        "encoding_variance_PC1": float(explained[0]),
        "encoding_variance_top3": float(explained.sum()),
        "max_VIF_with_price_bed": float(np.nanmax(vif_values)),
    })
encoding_diagnostics = pd.DataFrame(diagnostic_rows)
display(encoding_diagnostics)
# %% [markdown]
# ## 5 Lựa chọn đặc trưng và CV F1-macro
#
# Lọc thống kê dùng ANOVA F-test, Chi-square cho biến phân loại (qua bảng chéo), Mutual Information. Lọc mô hình dựa trên RandomForest, GradientBoosting; RFE trên Logistic Regression để kiểm tra lợi ích của việc bỏ đặc trưng. PCA và t-SNE chỉ dùng minh họa không gian dữ liệu; không áp dụng t-SNE trực tiếp làm đặc trưng dự báo trên test vì không có transform out-of-sample chuẩn. Mọi phép so sánh CV đều dùng duy nhất tập train, 5 folds và F1-macro.
# %%
small_cats = [c for c in categorical if X_train[c].nunique() < 100]
chi_table = []
for col in small_cats:
    cross = pd.crosstab(X_train[col], y_train)
    if cross.shape[0] > 1 and cross.shape[1] > 1:
        stat, p, dof, _ = stats.chi2_contingency(cross)
        chi_table.append({"feature": col, "chi2": stat, "p_value": p, "df": dof})
display(pd.DataFrame(chi_table))

# Frequency-coding categorical columns reduces explosion from cities/broker IDs.
def make_numeric_design(train, test):
    tr = train[numeric].copy()
    te = test[numeric].copy()
    for col in categorical:
        tr[col], te[col] = frequency_encode(train[col], test[col])
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    imputed_train = cast(np.ndarray, np.asarray(cast(Any, imputer.fit_transform(tr)), dtype=float))
    imputed_test = cast(np.ndarray, np.asarray(cast(Any, imputer.transform(te)), dtype=float))
    # Price/acre_lot are extremely skewed; RobustScaler alone leaves very large
    # values that impair LogisticRegression convergence and dominate PCA.
    # Transform measured/frequency-valued columns, keep missing indicators binary.
    quantile = QuantileTransformer(n_quantiles=min(1000, len(tr)),
                                   output_distribution="normal", random_state=SEED)
    arr_train = np.column_stack((quantile.fit_transform(imputed_train[:, :len(tr.columns)]),
                                 imputed_train[:, len(tr.columns):]))
    arr_test = np.column_stack((quantile.transform(imputed_test[:, :len(te.columns)]),
                                imputed_test[:, len(te.columns):]))
    names = imputer.get_feature_names_out(tr.columns)
    return arr_train, arr_test, list(names)

matrix_train, matrix_test, design_names = make_numeric_design(X_train, X_test)
anova, anova_p = f_classif(matrix_train, y_train)
mi = mutual_info_classif(matrix_train, y_train, random_state=SEED)
feature_stats = pd.DataFrame({"feature": design_names, "ANOVA_F": anova,
                              "ANOVA_p": anova_p, "MI": mi}).sort_values("MI", ascending=False)
display(feature_stats)

forest = RandomForestClassifier(n_estimators=140, max_depth=14, min_samples_leaf=5,
                                class_weight="balanced_subsample", random_state=SEED, n_jobs=1)
forest.fit(matrix_train, y_train)
gradient = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=20, random_state=SEED)
gradient.fit(matrix_train, y_train)

# HistGradientBoosting lacks feature_importances_; use permutation importance on an independent
# fraction of train to report importance without touching final test.
from sklearn.inspection import permutation_importance
sub_idx = np.random.default_rng(SEED).choice(len(y_train), min(2500, len(y_train)), replace=False)
permutation = permutation_importance(gradient, matrix_train[sub_idx], y_train.iloc[sub_idx],
                                     scoring="f1_macro", n_repeats=3, random_state=SEED)
permutation_means = np.asarray(cast(Any, getattr(cast(Any, permutation), "importances_mean")), dtype=float)
importance = pd.DataFrame({"feature": design_names, "RandomForest": forest.feature_importances_,
                           "GradientBoosting_perm": permutation_means})
display(importance.sort_values("RandomForest", ascending=False))

selector = RFE(estimator=LogisticRegression(max_iter=1600, tol=1e-3, class_weight="balanced"),
               n_features_to_select=max(3, len(design_names)//2), step=1)
selector.fit(matrix_train, y_train)
print("RFE chosen:", list(np.array(design_names)[selector.support_]))
rfecv = RFECV(LogisticRegression(max_iter=1600, tol=1e-3, class_weight="balanced"),
              step=1, cv=cv, scoring="f1_macro", min_features_to_select=3, n_jobs=1)
rfecv.fit(matrix_train, y_train)
print("RFECV optimal feature count:", rfecv.n_features_,
      "Features:", list(np.array(design_names)[rfecv.support_]))

indices_by_method = {
    "MI": np.argsort(mi)[::-1],
    "ANOVA": np.argsort(np.nan_to_num(anova))[::-1],
    "RandomForest": np.argsort(forest.feature_importances_)[::-1],
    "GradientBoosting": np.argsort(permutation_means)[::-1],
}
feature_cv = []
for method, ranked in indices_by_method.items():
    for nfeat in sorted(set([3, 5, min(8, matrix_train.shape[1]), matrix_train.shape[1]])):
        if method == "ANOVA":
            fold_selector = SelectKBest(score_func=f_classif, k=nfeat)
        elif method == "MI":
            fold_selector = SelectKBest(score_func=lambda a,b: mutual_info_classif(a,b,random_state=SEED), k=nfeat)
        else:
            # Supervised model-based ranking must be re-fitted within CV, not on all y_train.
            from sklearn.feature_selection import SelectFromModel
            base = (RandomForestClassifier(n_estimators=70, max_depth=10,
                                           random_state=SEED, n_jobs=1)
                    if method == "RandomForest" else
                    GradientBoostingClassifier(n_estimators=80, random_state=SEED))
            fold_selector = SelectFromModel(
                base,
                threshold=-np.inf, max_features=nfeat)
        # The fitted ranking above is for interpretation. Scoring uses fold-local ranking.
        model = make_pipeline(fold_selector,
                              LogisticRegression(max_iter=1600, tol=1e-3, class_weight="balanced"))
        scores = cross_val_score(model, matrix_train, y_train, cv=cv,
                                 scoring="f1_macro", n_jobs=1)
        feature_cv.append({"method": method, "n_features": nfeat,
                           "CV_F1_macro_mean": scores.mean(), "CV_std": scores.std()})
feature_cv = pd.DataFrame(feature_cv)
display(feature_cv.sort_values("CV_F1_macro_mean", ascending=False))
sns.lineplot(feature_cv, x="n_features", y="CV_F1_macro_mean", hue="method", marker="o")
plt.title("Độ nhạy CV F1-macro theo số lượng đặc trưng"); plt.show()

# IMPORTANT: The feature_cv table above is exploratory because matrix_train was
# imputed and frequency-encoded before fold splitting. Do not use its F1 as an
# unbiased estimate. The strict CV below fits every transformation inside folds.
strict_preprocessor = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"),
                           QuantileTransformer(n_quantiles=200,
                                               output_distribution="normal",
                                               random_state=SEED)), numeric),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore", min_frequency=30)), categorical),
])
strict_cv_rows = []
for k in [5, 10, 20]:
    strict_model = Pipeline([
        ("preprocess", strict_preprocessor),
        ("non_constant", VarianceThreshold()),
        ("selector", SelectKBest(score_func=f_classif, k=k)),
        ("classifier", LogisticRegression(max_iter=1600, tol=1e-3,
                                          class_weight="balanced")),
    ])
    values = cross_val_score(strict_model, X_train, y_train, cv=cv,
                             scoring="f1_macro", n_jobs=1)
    strict_cv_rows.append({"k": k, "CV_F1_macro": values.mean(), "CV_std": values.std()})
print("Strict fold-local preprocessing and feature selection:")
display(pd.DataFrame(strict_cv_rows))
# %%
from typing import Any, cast

reducer = PCA(
    n_components=min(3, matrix_train.shape[1]),
    random_state=SEED
)

pca_projection = np.asarray(
    cast(Any, reducer.fit_transform(matrix_train)),
    dtype=float
)

print("PCA explained variance:", reducer.explained_variance_ratio_)

sample_idx = np.random.default_rng(SEED).choice(
    len(matrix_train),
    min(1600, len(matrix_train)),
    replace=False
)

tsne_coord = np.asarray(
    cast(
        Any,
        TSNE(
            n_components=2,
            perplexity=35,
            learning_rate="auto",
            init="pca",
            random_state=SEED
        ).fit_transform(matrix_train[sample_idx])
    ),
    dtype=float
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.scatterplot(
    x=pca_projection[sample_idx, 0],
    y=pca_projection[sample_idx, 1],
    hue=y_train.iloc[sample_idx],
    s=14,
    alpha=0.6,
    ax=axes[0]
)

axes[0].set_title("PCA 2D")

sns.scatterplot(
    x=tsne_coord[:, 0],
    y=tsne_coord[:, 1],
    hue=y_train.iloc[sample_idx],
    s=14,
    alpha=0.6,
    ax=axes[1]
)

axes[1].set_title("t-SNE 2D")

plt.tight_layout()
plt.show()


# UMAP
try:
    import umap

    projection_umap = np.asarray(
        cast(
            Any,
            # Fixed seed keeps UMAP reproducible; UMAP runs single-threaded and may warn about n_jobs.
            umap.UMAP(
                n_neighbors=20,
                min_dist=0.1,
                n_jobs=1,
                random_state=SEED
            ).fit_transform(matrix_train[sample_idx])
        ),
        dtype=float
    )

    plt.figure(figsize=(6, 4))

    sns.scatterplot(
        x=projection_umap[:, 0],
        y=projection_umap[:, 1],
        hue=y_train.iloc[sample_idx],
        s=15,
        alpha=0.6
    )

    plt.title("UMAP 2D")
    plt.tight_layout()
    plt.show()

except ImportError:
    print("UMAP chưa cài: bỏ qua phần mở rộng trực quan hóa.")
# %% [markdown]
# ## 6 Thử nghiệm mất cân bằng lớp trên train בלבד
#
# So sánh SMOTE, ADASYN, RandomUnderSampler và baseline trên cùng tập test **chưa cân bằng**. Sử dụng các đặc trưng số và frequency encoding, không nội suy trên One-Hot hoặc mã Ordinal vốn không giữ ý nghĩa khoảng cách của phân loại. Hướng này vẫn cần thảo luận các giá trị kết hợp nhân tạo không có thật. SMOTE/ADASYN chỉ tạo mẫu phụ trong **train**. AUC multiclass theo OvR được báo cáo khi tất cả lớp có mặt và xác suất có thể tính được.
# %%
samplers = {"Original": None, "SMOTE": SMOTE(random_state=SEED, k_neighbors=5),
            "ADASYN": ADASYN(random_state=SEED, n_neighbors=5),
            "RandomUnderSampling": RandomUnderSampler(random_state=SEED)}
imbalance_results = []
for label, sampler in samplers.items():
    if sampler is None:
        train_x, train_y = matrix_train, y_train.to_numpy()
    else:
        try:
            train_x, train_y = sampler.fit_resample(matrix_train, y_train)
        except (ValueError, RuntimeError) as err:
            print(f"{label} không áp dụng được với phân bố nhãn hiện tại: {err}")
            continue
    model = LogisticRegression(max_iter=1600, tol=1e-3, class_weight=None,
                               random_state=SEED)
    model.fit(train_x, train_y)
    preds = model.predict(matrix_test)
    row = {"technique": label,
           "precision_macro": precision_score(y_test, preds, average="macro", zero_division=0),
           "recall_macro": recall_score(y_test, preds, average="macro", zero_division=0),
           "F1_macro": f1_score(y_test, preds, average="macro", zero_division=0)}
    try:
        proba = model.predict_proba(matrix_test)
        if len(model.classes_) == 2:
            row["AUC_ROC"] = roc_auc_score((y_test == model.classes_[1]).astype(int), proba[:, 1])
        else:
            row["AUC_ROC"] = roc_auc_score(y_test, proba, multi_class="ovr", average="macro",
                                           labels=model.classes_)
    except ValueError:
        row["AUC_ROC"] = np.nan
    imbalance_results.append(row)
display(pd.DataFrame(imbalance_results).sort_values("F1_macro", ascending=False))
# %% [markdown]
# ## 7 Nhận xét và giới hạn thực nghiệm
#
# - KNN k=10 có NRMSE thấp nhất (~0,6993) ở phép thử che missing MCAR 10% trên mẫu,
#   không bảo đảm tối ưu với missing thực. MICE chưa đạt ngưỡng dừng trong lần chạy đầu.
# - IQR gắn cờ 29,53% trong khi Z-score chỉ 2,37%; Jaccard IQR–Zscore ≈ 0,080.
#   Các quan sát giá nhà cực lớn có thể hợp lệ, nên lọc ngoại lai cần lý do nghiệp vụ.
# - One-Hot trên biến phân loại nhiều giá trị tạo 24 cột, Binary 14 cột;
#   Target Encoding dùng OOF để tránh học chính nhãn của bản ghi.
# - CV trên `matrix_train` đã xử lý trước là bảng **thăm dò**, vì tiền xử lý
#   đã học từ toàn bộ train trước lúc chia fold. Không lấy F1 bảng đó làm kết quả
#   cuối; phải ưu tiên bảng **Strict fold-local** và thử trên hold-out test.
# - QuantileTransformer được fit bên trong pipeline cho các CV nghiêm ngặt;
#   kết quả F1 của pipeline strict trong notebook và report là số liệu lần chạy này.
#
# - UMAP dùng `random_state` cố định để tái lập. UMAP cảnh báo rằng seed buộc chạy tuần tự (`n_jobs=1`); đây là thông báo về song song, không phải lỗi.
