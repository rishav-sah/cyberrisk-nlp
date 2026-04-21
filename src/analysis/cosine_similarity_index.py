"""
Compute Florackis et al. (2023) cybersecurity risk index.

For each firm i in fiscal year t:
  cs_score(i,t) = cosine_similarity(
      TF-IDF(firm i text, year t),
      mean TF-IDF(all major-breach firm texts, year t-1)
  )

Reference corpus: texts from firms flagged is_major_breach=True in training_sample.csv.
Fallback: if no major breaches in t-1, use t-2 reference corpus.
TF-IDF is fit once on the full corpus for a stable vocabulary.

Output: data/outputs/cybersecurity_risk_index.csv
  ticker, fyear, cs_score, ref_year, n_ref_docs, thin_ref
  fyear=2026 excluded (incomplete filings)
  thin_ref=True for fyear=2013 rows where n_ref_docs < 5
"""

import re
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT        = Path(__file__).resolve().parents[2]
EXTRACT_DIR = ROOT / "data/extracted_item1a_final"
SUMM_PATH   = ROOT / "data/outputs/item1a_extraction_final_summary.csv"
TRAIN_PATH  = ROOT / "data/outputs/training_sample.csv"
OUT_PATH    = ROOT / "data/outputs/cybersecurity_risk_index.csv"

# TF-IDF hyperparameters (Florackis-style)
TFIDF_PARAMS = dict(
    min_df=5,           # ignore terms appearing in fewer than 5 docs
    max_df=0.95,        # ignore terms appearing in >95% of docs
    sublinear_tf=True,  # log(1+tf) — standard for long documents
    ngram_range=(1, 2), # unigrams + bigrams
    max_features=50_000,
)


def accession_to_filing_year(accession: str) -> int:
    """Parse 2-digit year from accession number → 4-digit filing year."""
    yy = int(accession.split("-")[1])
    return 2000 + yy


def load_corpus_index(train: pd.DataFrame) -> dict:
    """
    Build index: (ticker, fyear) → text file path.
    Uses same fuzzy fyear resolution as build_training_sample:
      fyear = filing_year (exact) or filing_year-1.
    Skips NOCYBER files and missing paths.
    """
    print("Building corpus index...")
    summ = pd.read_csv(SUMM_PATH)
    summ = summ[summ["extracted"] == True].copy()
    summ["ticker"] = summ["ticker"].str.upper().str.strip()
    summ["filing_year"] = summ["accession"].apply(accession_to_filing_year)

    train_idx = set(zip(train["ticker"], train["fyear"]))

    def resolve_fyear(row):
        t, fy = row["ticker"], row["filing_year"]
        if (t, fy) in train_idx:
            return fy
        if (t, fy - 1) in train_idx:
            return fy - 1
        return fy

    summ["fyear"] = summ.apply(resolve_fyear, axis=1)

    index = {}
    missing = 0
    for _, row in summ.iterrows():
        p = Path(row["out_path"])
        if "_NOCYBER" in p.name:
            continue
        if not p.exists():
            missing += 1
            continue
        key = (row["ticker"], row["fyear"])
        index[key] = p  # last write wins if duplicates (later filing preferred)

    print(f"  {len(index):,} (ticker, fyear) entries  |  {missing} paths missing on disk")
    return index


def load_texts(index: dict) -> tuple:
    """Load all text files. Returns (keys, texts) parallel lists."""
    print(f"Loading {len(index):,} text files...")
    keys, texts = [], []
    for (ticker, fyear), path in sorted(index.items()):
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        keys.append((ticker, fyear))
        texts.append(text)
    print(f"  {len(texts):,} non-empty files loaded")
    return keys, texts


def build_tfidf(texts: list) -> tuple:
    """Fit TF-IDF on full corpus; return (vectorizer, sparse matrix)."""
    print(f"Fitting TF-IDF on {len(texts):,} documents...")
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    mat = vec.fit_transform(texts)
    print(f"  Vocabulary: {len(vec.vocabulary_):,} terms  |  Matrix: {mat.shape}")
    return vec, mat


def build_breach_year_map(train: pd.DataFrame, vec_index: dict) -> dict:
    """
    For each year t, collect row indices (in the TF-IDF matrix) of
    major-breach firms in year t.
    Returns {year: [row_idx, ...]}.
    """
    major_set = set(
        zip(train.loc[train["is_major_breach"] == True, "ticker"],
            train.loc[train["is_major_breach"] == True, "fyear"])
    )
    year_to_rows = {}
    for (ticker, fyear), row_idx in vec_index.items():
        if (ticker, fyear) in major_set:
            year_to_rows.setdefault(fyear, []).append(row_idx)
    return year_to_rows


def loo_ref_mean(mat, ref_rows: list, exclude_row: int) -> np.ndarray:
    """Mean TF-IDF of ref_rows excluding exclude_row (leave-one-out)."""
    remaining = [r for r in ref_rows if r != exclude_row]
    if not remaining:
        return None
    return np.asarray(mat[remaining].mean(axis=0))


def main():
    train = pd.read_csv(TRAIN_PATH)
    train["ticker"] = train["ticker"].str.upper().str.strip()

    index = load_corpus_index(train)
    keys, texts = load_texts(index)

    if not texts:
        raise RuntimeError("No texts loaded — check EXTRACT_DIR path.")

    _vec, mat = build_tfidf(texts)

    # (ticker, fyear) → row index in mat
    vec_index = {key: i for i, key in enumerate(keys)}

    year_to_breach_rows = build_breach_year_map(train, vec_index)

    major_set = set(
        zip(train.loc[train["is_major_breach"] == True, "ticker"],
            train.loc[train["is_major_breach"] == True, "fyear"])
    )

    all_years = sorted({fy for _, fy in keys})

    print(f"\nBreach reference years available: {sorted(year_to_breach_rows.keys())}")
    print(f"Scoring {len(all_years)} fiscal years: {all_years[0]}–{all_years[-1]}")

    records = []
    skipped_no_ref = 0
    loo_count = 0

    for t in all_years:
        # Reference corpus: major-breach firm texts from t-1; fallback to t-2
        ref_rows, ref_year = year_to_breach_rows.get(t - 1, []), t - 1
        if not ref_rows:
            ref_rows, ref_year = year_to_breach_rows.get(t - 2, []), t - 2
        if not ref_rows:
            n_skipped = sum(1 for _, fy in keys if fy == t)
            skipped_no_ref += n_skipped
            print(f"  fyear={t}: SKIPPED — no reference breach corpus (t-1 and t-2 empty)")
            continue

        # Shared mean for firms that are NOT in the ref corpus
        ref_mean_shared = np.asarray(mat[ref_rows].mean(axis=0))  # (1 x n_features)

        # Query: all firm-year t documents
        query_keys = [(tk, fy) for (tk, fy) in keys if fy == t]
        if not query_keys:
            continue

        loo_this_year = 0
        for (ticker, fyear) in query_keys:
            query_row = vec_index[(ticker, fyear)]

            # Leave-one-out: firm was major-breach at ref_year → in ref corpus
            firm_ref_row = vec_index.get((ticker, ref_year))
            if firm_ref_row is not None and (ticker, ref_year) in major_set:
                loo_vec = loo_ref_mean(mat, ref_rows, firm_ref_row)
                if loo_vec is None:
                    # Sole member of ref corpus — skip scoring entirely
                    continue
                ref_vec = loo_vec
                n_ref = len(ref_rows) - 1
                loo_this_year += 1
            else:
                ref_vec = ref_mean_shared
                n_ref = len(ref_rows)

            score = float(cosine_similarity(mat[[query_row]], ref_vec)[0, 0])
            records.append({
                "ticker":     ticker,
                "fyear":      fyear,
                "cs_score":   round(score, 6),
                "ref_year":   ref_year,
                "n_ref_docs": n_ref,
            })

        loo_count += loo_this_year
        loo_note = f"  [{loo_this_year} LOO]" if loo_this_year else ""
        print(f"  fyear={t}: {len(query_keys):>4} firms scored  "
              f"| ref_year={ref_year}  n_ref={len(ref_rows)}{loo_note}")

    if skipped_no_ref:
        print(f"\nWarning: {skipped_no_ref} firm-years skipped (no usable reference corpus)")
    print(f"Leave-one-out corrections applied: {loo_count}")

    if skipped_no_ref:
        print(f"\nWarning: {skipped_no_ref} firm-years skipped (no usable reference corpus)")

    out = (pd.DataFrame(records)
             .sort_values(["ticker", "fyear"])
             .reset_index(drop=True))

    # Drop fyear=2026: filings are incomplete mid-year
    pre_drop = len(out)
    out = out[out["fyear"] != 2026].reset_index(drop=True)
    if pre_drop - len(out):
        print(f"\nDropped {pre_drop - len(out)} fyear=2026 rows (incomplete filings)")

    # Flag thin reference corpus: fyear=2013 typically has n_ref_docs < 5
    out["thin_ref"] = (out["fyear"] == 2013) & (out["n_ref_docs"] < 5)

    print(f"\n=== Cosine Similarity Index Summary ===")
    print(f"Firm-years scored : {len(out):,}")
    print(f"Unique tickers    : {out['ticker'].nunique():,}")
    print(f"Fiscal year range : {out['fyear'].min()} – {out['fyear'].max()}")
    print(f"thin_ref flagged  : {out['thin_ref'].sum():,}")
    print(f"\ncs_score distribution:")
    print(out["cs_score"].describe().round(4).to_string())
    print(f"\nMean cs_score by year:")
    yr = out.groupby("fyear")["cs_score"].agg(n="count", mean="mean", std="std").round(4)
    print(yr.to_string())

    out.to_csv(OUT_PATH, index=False)
    print(f"\nSaved → {OUT_PATH}")


if __name__ == "__main__":
    main()
