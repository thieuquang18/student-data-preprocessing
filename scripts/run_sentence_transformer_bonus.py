"""Run the optional text embedding comparison used by notebook 03."""
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GroupShuffleSplit, cross_val_score, train_test_split
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261021
data = pd.read_csv(ROOT / "data/processed/text_sample.csv", low_memory=False)
data = data.dropna(subset=["text", "label"]).copy()
data["text"] = data["text"].astype(str)
data = data.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
if "parent_asin" in data:
    fallback = pd.Series([f"unknown_{i}" for i in range(len(data))], index=data.index)
    groups = data["parent_asin"].where(data["parent_asin"].notna(), fallback).astype(str)
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    i_train, _ = next(split.split(data, data["label"], groups=groups))
else:
    i_train, _ = train_test_split(np.arange(len(data)), stratify=data["label"],
                                  test_size=.2, random_state=SEED)
train = data.iloc[i_train].reset_index(drop=True)


def clean(text):
    text = html.unescape(str(text).lower())
    text = re.sub(r"<[^>]+>|https?://\S+|www\.\S+|(?<!\w)[@#][\w_]+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


clean_train = [clean(text) for text in train["text"]]
cap = min(3000, len(train))
idx = np.random.default_rng(SEED).choice(len(train), cap, replace=False)
sample_text = [clean_train[i] for i in idx]
gold = train.label.iloc[idx].to_numpy()
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = embedder.encode(sample_text, batch_size=64, show_progress_bar=True,
                             normalize_embeddings=True)
vectorizer = TfidfVectorizer(max_features=6000, min_df=2)
tfidf = vectorizer.fit_transform(sample_text)
group_count = len(np.unique(gold))
for name, matrix in [("TF-IDF", tfidf), ("SentenceTransformer", embeddings)]:
    clusters = KMeans(n_clusters=group_count, n_init=10, random_state=SEED).fit_predict(matrix)
    silhouette = silhouette_score(matrix, clusters, metric="cosine")
    scores = cross_val_score(LinearSVC(random_state=SEED), matrix, gold, cv=5,
                             scoring="f1_macro", n_jobs=1)
    print(f"{name}: KMeans_silhouette={silhouette:.6f}; "
          f"SVM_CV_F1_macro={scores.mean():.6f}; CV_std={scores.std():.6f}")
