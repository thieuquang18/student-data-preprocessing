"""Download authentic Kaggle datasets, validate schema, sample without synthesizing records."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone

import kagglehub
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
SOURCES = {
    "tabular": "ahmedshahriarsakib/usa-real-estate-dataset",
    "text": "fawadhossaini1415/amazon-fashion-800k-user-reviews-dataset",
}


def fingerprint(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(2 ** 20):
            sha.update(block)
    return sha.hexdigest()


def get_file(kind: str) -> Path:
    src_dir = Path(kagglehub.dataset_download(SOURCES[kind]))
    candidates = [p for p in src_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in {".csv", ".jsonl", ".parquet"}]
    if not candidates:
        raise FileNotFoundError(f"No CSV/JSONL/Parquet in {src_dir}; verify Kaggle data version.")
    chosen = max(candidates, key=lambda p: p.stat().st_size)
    dest = RAW / kind / chosen.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size != chosen.stat().st_size:
        shutil.copy2(chosen, dest)
    return dest


def chunk_reader(path: Path):
    ext = path.suffix.lower()
    if ext == ".csv":
        yield from pd.read_csv(path, chunksize=60_000, low_memory=False)
    elif ext == ".jsonl":
        yield from pd.read_json(path, lines=True, chunksize=30_000)
    else:
        import pyarrow.parquet as pq
        pq_file = pq.ParquetFile(path)
        for batch in pq_file.iter_batches(batch_size=30_000):
            yield batch.to_pandas()


def sample_rows(path: Path, n: int, seed: int) -> tuple[pd.DataFrame, int]:
    """Uniform reservoir sample by row; O(n) space, exact reproducibility."""
    rng = np.random.default_rng(seed)
    reservoir = []
    count = 0
    columns = None
    for chunk in chunk_reader(path):
        if columns is None:
            columns = list(chunk.columns)
        for record in chunk.itertuples(index=False, name=None):
            count += 1
            if len(reservoir) < n:
                reservoir.append(record)
            else:
                replace_idx = int(rng.integers(0, count))
                if replace_idx < n:
                    reservoir[replace_idx] = record
    return pd.DataFrame.from_records(reservoir, columns=columns), count


def standardize_text(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip().lower() for c in df.columns]
    text_col = next((c for c in ["text", "review_text", "reviewtext", "content"] if c in df), None)
    if text_col is None:
        raise ValueError(f"Text column not found. Columns: {df.columns.tolist()}")
    df["text"] = df[text_col].fillna("").astype(str)
    if "target" in df:
        vals = df["target"].astype(str).str.lower().str.strip()
        labels = vals.replace({"-1.0": "negative", "-1": "negative", "0.0": "neutral", "0": "neutral",
                               "1.0": "positive", "1": "positive", "neg": "negative", "pos": "positive"})
        df["label"] = labels
    else:
        rating_col = next((c for c in ["rating", "overall", "stars", "score"] if c in df), None)
        if rating_col is None:
            raise ValueError("No sentiment label nor rating column.")
        rating = pd.to_numeric(df[rating_col], errors="coerce")
        df["label"] = np.select([rating <= 2, rating == 3, rating >= 4],
                                ["negative", "neutral", "positive"], default="invalid")
    df = df[df["text"].str.strip().str.len().ge(5) & df["label"].isin(["negative", "neutral", "positive"])]
    return df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = {"generated_utc": datetime.now(timezone.utc).isoformat(), "datasets": {}}
    for kind, size in [("tabular", 30_000), ("text", 24_000)]:
        path = get_file(kind)
        df, population = sample_rows(path, n=size + (4_000 if kind == "text" else 0), seed=20261021)
        if kind == "tabular":
            df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
            required = {"price", "bed", "bath", "acre_lot", "house_size", "city", "state", "status"}
            if not required.issubset(df.columns):
                raise ValueError(f"Tabular schema changed; missing {required - set(df.columns)}")
            if len(df) < 10_000 or len(df.columns) < 10:
                raise ValueError("Tabular data does not satisfy row / attribute minimum.")
            high_missing = df.isna().mean()
            if not high_missing.ge(.05).any():
                raise ValueError("No tabular column has >=5% missing; verify sampled file.")
        else:
            df = standardize_text(df)
            if len(df) > size:
                df = df.sample(n=size, random_state=20261021).reset_index(drop=True)
            if len(df) < 10_000 or df["label"].nunique() < 2:
                raise ValueError("Text data does not meet >=10k examples and >=2 labels.")
        dest = OUT / f"{kind}_sample.csv"
        df.to_csv(dest, index=False)
        audit["datasets"][kind] = {
            "kaggle_dataset": SOURCES[kind], "raw_file": path.name,
            "raw_sha256": fingerprint(path), "total_rows_scanned": population,
            "sample_rows": len(df), "sample_columns": len(df.columns),
            "sample_sha256": fingerprint(dest), "columns": df.columns.tolist(),
            "missing_rate": {c: round(float(v), 5) for c, v in df.isna().mean().items()},
        }
        print(f"{kind}: {population:,} original rows -> {len(df):,} authentic sampled rows")
    (OUT / "provenance.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Recorded data provenance in data/processed/provenance.json")


def ensure_data(root: Path | None = None) -> None:
    """Use prepared samples when present; otherwise download and prepare both datasets."""
    root = Path(root) if root is not None else ROOT
    required = [root / "data" / "processed" / f"{kind}_sample.csv" for kind in ("tabular", "text")]
    if all(path.exists() for path in required):
        return
    print("Prepared samples are missing; running the reproducible Kaggle preparation pipeline.")
    main()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        raise
