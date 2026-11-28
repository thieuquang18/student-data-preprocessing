# %% [markdown]
# # Phần B Tiền xử lý dữ liệu văn bản
#
# Dữ liệu: đánh giá Amazon Fashion , nguồn Kaggle <https://www.kaggle.com/datasets/fawadhossaini1415/amazon-fashion-800k-user-reviews-dataset>, dẫn nguồn thực McAuley Lab Amazon Reviews 2023. Nhãn cảm xúc được suy từ rating (-1, 0, 1); có thể nhiễu khi đánh giá sao không cùng sắc thái với văn bản. Bản trên Kaggle đã được uploader cân bằng lại một số nhãn, nên không đại diện tỉ lệ nhãn tự nhiên.
#
# Pipeline được fit trên tập train; không để BPE, TF-IDF hoặc các từ điển học từ test. Khi cùng `parent_asin` xuất hiện trong nhiều đánh giá, tách theo mã sản phẩm nhằm giảm nguy cơ rò rỉ.
# %%
from pathlib import Path
import sys
import os, re, html
import warnings
from collections import Counter
from typing import Any, cast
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
from scipy.sparse import hstack, issparse
from sklearn.model_selection import GroupShuffleSplit, train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, silhouette_score
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.feature_selection import mutual_info_classif
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
import nltk
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from gensim.models import Word2Vec
from wordcloud import WordCloud

ROOT = Path.cwd().resolve()
if not (ROOT / "scripts" / "prepare_data.py").is_file():
    ROOT = ROOT.parent
if not (ROOT / "scripts" / "prepare_data.py").is_file():
    raise FileNotFoundError("scripts/prepare_data.py not found from notebook or project folder")
sys.path.insert(0, str(ROOT))
from scripts.prepare_data import ensure_data
ensure_data(ROOT)
SEED = 20261021
data = pd.read_csv(ROOT/"data"/"processed"/"text_sample.csv", low_memory=False)
data = data.dropna(subset=["text", "label"]).copy()
data["text"] = data["text"].astype(str)
data = data.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
if "parent_asin" in data:
    fallback = pd.Series([f"unknown_{i}" for i in range(len(data))], index=data.index)
    groups = data["parent_asin"].where(data["parent_asin"].notna(), fallback).astype(str)
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    i_train, i_test = next(split.split(data, data["label"], groups=groups))
else:
    i_train, i_test = train_test_split(np.arange(len(data)), stratify=data["label"],
                                      test_size=.2, random_state=SEED)
train, test = data.iloc[i_train].reset_index(drop=True), data.iloc[i_test].reset_index(drop=True)
display(data["label"].value_counts().to_frame("n_reviews"))
# %% [markdown]
# ## 1 Text EDA độ dài và phân bố lớp
#
# Đo số từ bằng regex Unicode và số ký tự gồm khoảng trắng. Mann–Whitney U kiểm tra H0: hai lớp có phân phối độ dài giống nhau. Kiểm tra theo từng cặp, báo cáo số phép thử và lưu ý cần hiệu chỉnh multiple comparison (Holm nếu đánh giá tất cả cặp). Với >2 lớp, việc báo cáo một cặp chỉ là phân tích minh họa, không phải kiểm định cho mọi nhãn.
# %%
def word_tokens(s):
    return re.findall(r"\b[a-z]+(?:'[a-z]+)?\b", str(s).lower())

data["word_length"] = data["text"].map(lambda x: len(word_tokens(x)))
data["char_length"] = data["text"].str.len()
display(data.groupby("label")[["word_length", "char_length"]].agg(["mean", "median", "std", "count"]).round(2))
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(data=data, x="label", y="word_length", showfliers=False, ax=axes[0])
axes[0].set_title("Độ dài từ theo nhãn")
sns.histplot(data=data, x="char_length", hue="label", bins=50, element="step", stat="density",
             common_norm=False, ax=axes[1])
axes[1].set_xlim(0, data["char_length"].quantile(.99))
axes[1].set_title("Độ dài ký tự theo nhãn (hiển thị ≤ P99)")
plt.tight_layout(); plt.show()

labels = sorted(data["label"].unique())
mw_results = []
from itertools import combinations
for a, b in combinations(labels, 2):
    x = data.loc[data.label == a, "word_length"]
    y = data.loc[data.label == b, "word_length"]
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    mw_results.append({"class_1": a, "class_2": b, "U": u.statistic,
                       "p_value": u.pvalue, "median_1": x.median(), "median_2": y.median(),
                       "rank_biserial_abs": abs(1 - 2*u.statistic/(len(x)*len(y)))})
mw_table = pd.DataFrame(mw_results).sort_values("p_value").reset_index(drop=True)
mw_table["holm_threshold"] = .05 / (len(mw_table) - mw_table.index)
display(mw_table)
# %% [markdown]
# ## 2 Tần suất từ, Word Cloud, TTR và Zipf
#
# Type-token ratio = số từ khác nhau / tổng số từ. TTR phụ thuộc mạnh vào kích thước mẫu; không so TTR của các lớp có số token khác nhau như một thước đo thuần túy của độ phong phú từ. Zipf được kiểm tra bằng đồ thị log(rank)–log(freq) và độ dốc hồi quy, không phải chứng minh luật đúng tuyệt đối.
# %%
lexical = {}
all_counts = Counter()
for label in labels:
    tokens = [token for text in data.loc[data.label == label, "text"] for token in word_tokens(text)]
    counts = Counter(tokens)
    lexical[label] = {"tokens": len(tokens), "types": len(counts),
                      "TTR": len(counts)/len(tokens), "top_50": counts.most_common(50)}
    all_counts.update(counts)
    print(f"Lớp {label}: token={len(tokens)}, type={len(counts)}, TTR={lexical[label]['TTR']:.4f}")
    display(pd.DataFrame(counts.most_common(50), columns=["word", "frequency"]))
    wc = WordCloud(width=850, height=320, background_color="white", max_words=100).generate_from_frequencies(counts)
    plt.figure(figsize=(10, 3)); plt.imshow(wc); plt.axis("off"); plt.title(f"Word cloud: {label}"); plt.show()

frequencies = np.array(sorted(all_counts.values(), reverse=True))
ranks = np.arange(1, len(frequencies)+1)
zipf_n = min(len(ranks), 15000)
log_ranks = np.log(ranks[:zipf_n])
log_frequencies = np.log(frequencies[:zipf_n])
zipf_slope, _ = np.polyfit(log_ranks, log_frequencies, deg=1)
zipf_r_squared = float(np.corrcoef(log_ranks, log_frequencies)[0, 1] ** 2)
print("Zipf log-log slope:", float(zipf_slope), "R²:", zipf_r_squared)
plt.figure(figsize=(6, 4)); plt.loglog(ranks, frequencies, alpha=.7)
plt.xlabel("Rank"); plt.ylabel("Word frequency"); plt.title("Phân phối Zipf log-log"); plt.show()
# %% [markdown]
# ## 3 Pipeline chuẩn hóa từng bước có ablation
#
# Thứ tự được ghi rõ và đo thay đổi: hạ chữ thường → loại HTML → URL → mention và hashtag → kí tự/số không cần thiết → khoảng trắng. Với bài phân loại cảm xúc, từ phủ định (not, never) và con số có thể mang ý nghĩa; do đó bỏ số cần xem xét qua F1 thay vì mặc định tốt hơn. Không thực hiện suy luận trên tập test để quyết định quy tắc.
# %%
def s_lower(t): return t.lower()
def s_html(t): return re.sub(r"<[^>]+>", " ", html.unescape(t))
def s_url(t): return re.sub(r"https?://\S+|www\.\S+", " ", t)
def s_social(t): return re.sub(r"(?<!\w)[@#][\w_]+", " ", t)
def s_special(t): return re.sub(r"[^a-z\s']", " ", t)
def s_spaces(t): return re.sub(r"\s+", " ", t).strip()

STAGES = [("lowercase", s_lower), ("remove_html", s_html), ("remove_urls", s_url),
          ("remove_mentions_hashtags", s_social), ("remove_special_digits", s_special),
          ("normalize_whitespace", s_spaces)]
normalized = train["text"].tolist()
stage_stats = []
for name, func in STAGES:
    before = Counter(token for s in normalized for token in word_tokens(s))
    normalized = [func(t) for t in normalized]
    after = Counter(token for s in normalized for token in word_tokens(s))
    stage_stats.append({"stage": name, "vocab_before": len(before), "vocab_after": len(after),
                        "vocab_change_%": 100*(len(after)-len(before))/max(1, len(before)),
                        "mean_word_len": np.mean([len(word_tokens(t)) for t in normalized]),
                        "mean_char_len": np.mean([len(t) for t in normalized])})
display(pd.DataFrame(stage_stats))
clean_train = [s_spaces(s_special(s_social(s_url(s_html(s_lower(t)))))) for t in train["text"]]
clean_test = [s_spaces(s_special(s_social(s_url(s_html(s_lower(t)))))) for t in test["text"]]
# %% [markdown]
# ## 4 Bốn chiến lược tokenization và tỉ lệ OOV
#
# Với từng chiến lược, token vocab được học trên train và OOV tính trên test dưới cùng **đơn vị** của chính tokenization. Sentence-level thường có OOV cao vì một câu nguyên vẹn hiếm khi lặp lại, còn BPE có thể ghép hầu hết từ từ subword đã học. Các số OOV không so sánh ngang như nhau nếu đơn vị token khác nhau.
# %%
def sentence_tokens(text):
    return [a.strip() for a in re.split(r"(?<=[.!?])\s+", text) if a.strip()]
tokenizers = {
    "word_NLTK": lambda t: [w for w in nltk.wordpunct_tokenize(t) if re.fullmatch(r"[a-z]+", w)],
    "sentence": sentence_tokens,
    "character": list,
}

def summarize_tokenizer(name, tokenizer, src_train, src_test):
    train_tokens = [token for s in src_train for token in tokenizer(s)]
    test_tokens = [token for s in src_test for token in tokenizer(s)]
    vocabulary = set(train_tokens)
    return {"tokenizer": name, "train_vocab": len(vocabulary),
            "test_OOV_rate": sum(t not in vocabulary for t in test_tokens)/max(1,len(test_tokens)),
            "mean_train_sequence": len(train_tokens)/max(1,len(src_train))}

# Preserve sentence punctuation for the sentence tokenizer; punctuation was removed in the
# normalization branch above, so using that branch would collapse whole reviews to one unit.
sentence_train = [s_spaces(s_social(s_url(s_html(s_lower(t))))) for t in train["text"]]
sentence_test = [s_spaces(s_social(s_url(s_html(s_lower(t))))) for t in test["text"]]
token_results = [summarize_tokenizer(name, func,
                   sentence_train if name == "sentence" else clean_train,
                   sentence_test if name == "sentence" else clean_test)
                 for name, func in tokenizers.items()]
bpe = Tokenizer(models.BPE(unk_token="[UNK]"))
bpe.pre_tokenizer = pre_tokenizers.Whitespace()
bpe.train_from_iterator(clean_train,
    trainer=trainers.BpeTrainer(vocab_size=8000, min_frequency=2, special_tokens=["[UNK]"]))
bpe_train = [bpe.encode(s).tokens for s in clean_train]
bpe_test = [bpe.encode(s).tokens for s in clean_test]
token_results.append({"tokenizer": "BPE", "train_vocab": bpe.get_vocab_size(),
                      "test_OOV_rate": sum(t == "[UNK]" for ts in bpe_test for t in ts) /
                                       max(1, sum(map(len,bpe_test))),
                      "mean_train_sequence": np.mean([len(t) for t in bpe_train])})
display(pd.DataFrame(token_results))
# %% [markdown]
# ## 5 Stop words đánh giá bằng MI và Naive Bayes
#
# Việc loại stop words không luôn tăng chất lượng vì `not`, `no`, `never` mang tín hiệu phủ định. So sánh vectorizer trước/sau với cùng train/test và cùng cấu hình MultinomialNB. Mutual Information trung bình được tính trên 300 đặc trưng từ phổ biến, là thước đo phụ thuộc từ-nhãn chứ không phải độ chính xác của mô hình.
# %%
from typing import Any, cast

stopwords = set(ENGLISH_STOP_WORDS)
stopwords_keep_negation = stopwords - {"no", "not", "nor", "never"}

texts_without_stopwords = [
    " ".join(w for w in word_tokens(t) if w not in stopwords_keep_negation)
    for t in clean_train
]

tests_without_stopwords = [
    " ".join(w for w in word_tokens(t) if w not in stopwords_keep_negation)
    for t in clean_test
]


def stopword_experiment(name, text_train, text_test):
    vectorizer = CountVectorizer(max_features=4000, min_df=3)

    V_train = cast(Any, vectorizer.fit_transform(text_train))
    V_test = vectorizer.transform(text_test)

    clf = MultinomialNB(alpha=1.0)
    clf.fit(V_train, train["label"])

    predictions = clf.predict(V_test)

    mi_feature_count = min(300, V_train.shape[1])
    mi_features = V_train[:, :mi_feature_count]

    MI = mutual_info_classif(
        cast(Any, mi_features),
        train["label"].to_numpy(),
        discrete_features=True,
        random_state=SEED
    )

    return {
        "approach": name,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "mean_word_MI_300": float(np.mean(MI)),
        "test_NB_F1_macro": f1_score(
            test["label"],
            predictions,
            average="macro"
        )
    }


stopword_scores = pd.DataFrame([
    stopword_experiment(
        "Keep stopwords",
        clean_train,
        clean_test
    ),
    stopword_experiment(
        "Remove except negation",
        texts_without_stopwords,
        tests_without_stopwords
    )
])

display(stopword_scores)
# %% [markdown]
# ## 6 Porter Snowball WordNet và collision rate
#
# Collision rate định nghĩa ở đây: tỉ lệ **dạng từ gốc khác nhau** trong train bị ánh xạ vào một dạng có ít nhất hai từ gốc; thống kê này khác tỷ lệ token được rút gọn. Đánh giá 5-fold F1-macro LogisticRegression trên **train**, không dùng test để chọn kỹ thuật. WordNet Lemmatizer là baseline từ vựng có mặc định danh từ; không tự làm phân tích POS cho mọi từ.
# %%
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
porter = PorterStemmer()
snowball = SnowballStemmer("english")
lemmatizer = WordNetLemmatizer()
transforms = {"Identity": lambda x:x,
              "Porter": porter.stem,
              "Snowball": snowball.stem,
              "WordNet": lemmatizer.lemmatize}
unique_words = set(w for text in clean_train for w in word_tokens(text))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
stem_results = []
stemmed_texts = {}
for name, transform in transforms.items():
    roots = [transform(w) for w in unique_words]
    multiplicities = Counter(roots)
    collision = sum(multiplicities[root] > 1 for root in roots) / max(1, len(roots))
    strings = [" ".join(map(transform, word_tokens(t))) for t in clean_train]
    stemmed_texts[name] = strings
    # Learn vocabulary/IDF separately inside every CV training fold.
    model_cv = __import__("sklearn.pipeline", fromlist=["make_pipeline"]).make_pipeline(
        TfidfVectorizer(max_features=6000, min_df=3, ngram_range=(1,1)),
        LogisticRegression(max_iter=500))
    # Sequential CV avoids loky resource-tracker cleanup errors on Windows.
    scores = cross_val_score(model_cv, cast(Any, strings), train["label"],
                             cv=cv, scoring="f1_macro", n_jobs=1)
    stem_results.append({"method": name, "collision_rate": collision,
                         "vocabulary_after": len(set(roots)),
                         "CV_F1_macro_mean": scores.mean(), "CV_std": scores.std()})
display(pd.DataFrame(stem_results).sort_values("CV_F1_macro_mean", ascending=False))
# %% [markdown]
# ## 7 BoW TF-IDF n-gram và Word2Vec
#
# Report số chiều, sparsity = 1 - nnz/(n × d) với ma trận thưa, độ tương đồng cosine của cặp cùng/khác nhãn, t-SNE 2D và silhouette score. Word2Vec chỉ học trên train, biểu diễn văn bản bằng trung bình các từ đã xuất hiện (một baseline đơn giản, có thể làm mất trật tự từ). Dùng cùng một tập con văn bản để so các biểu diễn; giảm chiều TruncatedSVD trước t-SNE với ma trận sparse để tiết kiệm RAM.
# %%
representations = {}
for model_name, vectorizer in [
    ("BoW_1", CountVectorizer(max_features=8000, min_df=3)),
    ("TFIDF_1", TfidfVectorizer(ngram_range=(1,1), max_features=8000, min_df=3)),
    ("TFIDF_2", TfidfVectorizer(ngram_range=(1,2), max_features=10000, min_df=3)),
    ("TFIDF_3", TfidfVectorizer(ngram_range=(1,3), max_features=12000, min_df=3))]:
    Xtr = vectorizer.fit_transform(clean_train)
    Xte = vectorizer.transform(clean_test)
    representations[model_name] = (Xtr, Xte)

sentences = [word_tokens(s) for s in clean_train]
w2v = Word2Vec(sentences=sentences, vector_size=100, window=5, min_count=2,
               workers=1, epochs=5, seed=SEED)
def average_word_vectors(texts):
    output = np.zeros((len(texts), w2v.vector_size), dtype=np.float32)
    for i, s in enumerate(texts):
        vectors = [w2v.wv[w] for w in word_tokens(s) if w in w2v.wv]
        if vectors: output[i] = np.mean(vectors, axis=0)
    return output
representations["Word2Vec_avg"] = (average_word_vectors(clean_train),
                                   average_word_vectors(clean_test))

def sparsity(X):
    if issparse(X): return 1 - X.nnz/(X.shape[0]*X.shape[1])
    return float(np.mean(X == 0))

def mean_pair_cosine(mat, labels_vec, same=True, n_pairs=200):
    rng = np.random.default_rng(SEED)
    y_arr = np.asarray(labels_vec)
    normalized = normalize(cast(Any, mat))
    results = []
    attempts = 0
    while len(results) < n_pairs and attempts < n_pairs*40:
        attempts += 1
        a,b = rng.integers(0, len(y_arr), size=2)
        if a == b or (y_arr[a] == y_arr[b]) != same: continue
        if issparse(normalized):
            sparse_normalized = cast(Any, normalized)
            value = float(sparse_normalized[a].multiply(sparse_normalized[b]).sum())
        else:
            value = float(normalized[a] @ normalized[b])
        results.append(value)
    return float(np.mean(results)) if results else np.nan

scores = []
rng = np.random.default_rng(SEED)
indices = rng.choice(len(train), size=min(900, len(train)), replace=False)
for name, (Xtr, Xte) in representations.items():
    if issparse(Xtr):
        reduced = TruncatedSVD(n_components=min(50, Xtr.shape[1]-1), random_state=SEED).fit_transform(Xtr[indices])
    else:
        reduced = Xtr[indices]
    if len(np.unique(train.label.iloc[indices])) >= 2:
        silhouette = silhouette_score(reduced, train.label.iloc[indices].values,
                                      metric="cosine")
    else:
        silhouette = np.nan
    scores.append({"representation": name, "n_dimensions": Xtr.shape[1],
                   "sparsity_ratio": sparsity(Xtr),
                   "cosine_same_label": mean_pair_cosine(Xtr[indices], train.label.iloc[indices], same=True),
                   "cosine_other_label": mean_pair_cosine(Xtr[indices], train.label.iloc[indices], same=False),
                   "silhouette_cosine": silhouette})
    if name in {"TFIDF_2", "Word2Vec_avg"}:
        pts = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=30,
                   random_state=SEED).fit_transform(reduced)
        sns.scatterplot(x=pts[:,0], y=pts[:,1], hue=train.label.iloc[indices], s=18, alpha=.7)
        plt.title(f"{name} — t-SNE"); plt.show()
representation_scores = pd.DataFrame(scores)
display(representation_scores.sort_values("silhouette_cosine", ascending=False))
# %% [markdown]
# ## 8 Sentence Transformer và SVM
#
# Đã chạy `all-MiniLM-L6-v2` trên cùng subset 3.000 review với TF-IDF. Bật `RUN_BONUS=1` để tái chạy thí nghiệm; kết quả thực tế hiện có: Sentence Transformer K-Means silhouette 0,0648 và Linear SVM 5-fold F1-macro 0,5488 (std 0,0183); TF-IDF lần lượt 0,0129 và 0,5746 (std 0,0056).
# %%
if os.environ.get("RUN_BONUS") == "1":
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    from sklearn.svm import LinearSVC
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                   local_files_only=True)
    cap = min(3000, len(train))
    idx = np.random.default_rng(SEED).choice(len(train), cap, replace=False)
    sample_text = [clean_train[i] for i in idx]
    gold = train.label.iloc[idx].to_numpy()
    embeddings = embedder.encode(sample_text, batch_size=64, show_progress_bar=False,
                                 normalize_embeddings=True)
    vec = TfidfVectorizer(max_features=6000, min_df=2)
    tfidf_small = vec.fit_transform(sample_text)
    groups = len(np.unique(gold))
    bonus = []
    for name, matrix in [("TF-IDF", tfidf_small), ("SentenceTransformer", embeddings)]:
        clusters = KMeans(n_clusters=groups, n_init=10, random_state=SEED).fit_predict(matrix)
        sil = silhouette_score(matrix, clusters, metric="cosine")
        cv_scores = cross_val_score(LinearSVC(random_state=SEED), matrix, gold, cv=5,
                                    scoring="f1_macro", n_jobs=1)
        bonus.append({"method": name, "KMeans_silhouette": sil,
                      "SVM_CV_F1_macro": cv_scores.mean(), "CV_std": cv_scores.std()})
    display(pd.DataFrame(bonus))
else:
    print("Sentence Transformer: CHƯA CHẠY. Bật RUN_BONUS=1 để tính chỉ số thực nghiệm.")
# %% [markdown]
# ## 9 Deep Learning phân loại cảm xúc bằng PyTorch BiLSTM
#
# Mạng BiLSTM đọc chuỗi token từ hai hướng. Mỗi token được ánh xạ thành vector embedding; trạng thái ẩn cuối hai hướng được nối và đưa vào lớp tuyến tính softmax. Với nhãn one-hot $y_i$, hàm mất mát cross-entropy là $L=-\frac{1}{N}\sum_i\sum_c y_{ic}\log p_{ic}$. Từ điển chỉ học trên train; token ngoài từ điển thành `<UNK>`, chuỗi bị cắt/padding ở 120 token. Dùng tối đa 6.000 review train lấy mẫu có seed cố định để giới hạn chi phí CPU. Test giữ nguyên theo group split sản phẩm; không dùng để chọn epoch. Đây là mô hình huấn luyện từ đầu, không phải embedding tiền huấn luyện.
# %%
import random
import torch
from torch import nn
from sklearn.metrics import accuracy_score, classification_report, f1_score

DL_SEED = SEED
random.seed(DL_SEED)
np.random.seed(DL_SEED)
torch.manual_seed(DL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(DL_SEED)
torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_TOKENS = 120
MAX_VOCAB = 20000
DL_TRAIN_CAP = min(6000, len(train))
dl_rng = np.random.default_rng(DL_SEED)
dl_train_idx = np.sort(dl_rng.choice(len(train), DL_TRAIN_CAP, replace=False))
dl_train_text = [clean_train[i] for i in dl_train_idx]
dl_train_labels = train["label"].iloc[dl_train_idx].astype(str).tolist()
dl_test_text = clean_test
dl_test_labels = test["label"].astype(str).tolist()
dl_classes = sorted(set(dl_train_labels))
label_to_id = {label: idx for idx, label in enumerate(dl_classes)}

dl_word_counts = Counter(token for text in dl_train_text for token in word_tokens(text))
dl_vocab = {"<PAD>": 0, "<UNK>": 1}
for token, _ in dl_word_counts.most_common(MAX_VOCAB - len(dl_vocab)):
    dl_vocab[token] = len(dl_vocab)

def encode_review(text):
    token_ids = [dl_vocab.get(token, 1) for token in word_tokens(text)[:MAX_TOKENS]]
    token_ids += [0] * (MAX_TOKENS - len(token_ids))
    return token_ids

X_dl_train = torch.tensor([encode_review(text) for text in dl_train_text], dtype=torch.long)
y_dl_train = torch.tensor([label_to_id[label] for label in dl_train_labels], dtype=torch.long)
X_dl_test = torch.tensor([encode_review(text) for text in dl_test_text], dtype=torch.long)
y_dl_test = torch.tensor([label_to_id[label] for label in dl_test_labels], dtype=torch.long)

class ReviewBiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, n_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_dim * 2, n_classes)

    def forward(self, token_ids):
        _, (hidden, _) = self.lstm(self.embedding(token_ids))
        joined = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(self.dropout(joined))

dl_model = ReviewBiLSTM(len(dl_vocab), embedding_dim=64, hidden_dim=64,
                        n_classes=len(dl_classes)).to(torch_device)
dl_optimizer = torch.optim.Adam(dl_model.parameters(), lr=1e-3)
dl_loss_fn = nn.CrossEntropyLoss()
DL_EPOCHS = 3
dl_epoch_losses = []
for epoch in range(DL_EPOCHS):
    dl_model.train()
    total_loss = 0.0
    shuffled_indices = torch.randperm(len(X_dl_train))
    for batch_indices in shuffled_indices.split(128):
        batch_x = X_dl_train[batch_indices].to(torch_device)
        batch_y = y_dl_train[batch_indices].to(torch_device)
        dl_optimizer.zero_grad()
        logits = dl_model(batch_x)
        loss = dl_loss_fn(logits, batch_y)
        loss.backward()
        dl_optimizer.step()
        total_loss += loss.item() * len(batch_y)
    train_example_count = X_dl_train.shape[0]
    epoch_loss = total_loss / train_example_count
    dl_epoch_losses.append(epoch_loss)
    print(f"Epoch {epoch + 1}/{DL_EPOCHS} — train loss: {epoch_loss:.4f}")

dl_model.eval()
dl_predictions = []
with torch.no_grad():
    for start in range(0, len(X_dl_test), 256):
        logits = dl_model(X_dl_test[start:start + 256].to(torch_device))
        dl_predictions.extend(logits.argmax(dim=1).cpu().tolist())
dl_true_ids = y_dl_test.numpy()
dl_accuracy = float(accuracy_score(dl_true_ids, dl_predictions))
dl_f1_macro = float(f1_score(dl_true_ids, dl_predictions, average="macro"))
dl_report = classification_report(dl_true_ids, dl_predictions,
                                  labels=list(range(len(dl_classes))),
                                  target_names=dl_classes, output_dict=True,
                                  zero_division=0)
print(f"PyTorch BiLSTM — test accuracy: {dl_accuracy:.4f}; test F1-macro: {dl_f1_macro:.4f}")
print("Thiết bị:", torch_device, "| train:", len(X_dl_train), "| test:", len(X_dl_test),
      "| vocab:", len(dl_vocab), "| max tokens:", MAX_TOKENS)
display(pd.DataFrame(dl_report).T.round(4))

# %% [markdown]
# ## 10 Thảo luận kết quả từ lần thực nghiệm
# Thảo luận kết quả từ lần thực nghiệm
#
# - Độ dài từ trung vị theo negative, neutral, positive lần lượt là 20, 22, 18;
#   Mann–Whitney U cho p-value nhỏ nhưng kích thước hiệu ứng đều nhỏ (< 0,121).
# - Đường Zipf log-log có R² ≈ 0,978. TTR chênh lệch giữa các lớp nhưng cỡ
#   văn bản mỗi lớp khác nhau, nên không dùng TTR thô để xếp hạng vốn từ.
# - Word-level OOV ≈ 1,14%, Sentence-level ≈ 93,74%, Character/BPE ≈ 0%.
#   Các đơn vị token khác nhau nên không được so sánh trực tiếp như cùng thước đo.
# - Bỏ stop words (có giữ phủ định) làm NB F1-macro giảm 0,6305 → 0,6119.
#   Logistic 5-fold F1 của Identity cao hơn một chút so với stemming/WordNet;
#   khác biệt chỉ vài phần nghìn, chưa chứng tỏ stemming đem lại lợi ích đáng kể.
# - TF-IDF rất thưa (~99,6%); silhouette ở các biểu diễn gần 0 hoặc âm,
#   phù hợp nhận xét chưa có cấu trúc cụm cảm xúc tách biệt rõ.
# - Trên cùng 3.000 review, Sentence Transformer có silhouette 0,0648,
#   còn TF-IDF có 0,0129. TF-IDF đạt F1-macro CV 0,5746, cao hơn embedding
#   (0,5488) trong lần chạy này; không suy rộng kết luận ngoài subset đã thử.

# - BiLSTM PyTorch được huấn luyện từ đầu trên tối đa 6.000 review của train; accuracy và F1-macro trên test theo group sản phẩm được in trực tiếp ở mục 9. Chỉ so sánh với các mô hình khác khi cùng tập test và giao thức đánh giá.
