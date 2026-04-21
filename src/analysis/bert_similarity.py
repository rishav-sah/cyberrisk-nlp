#!/usr/bin/env python3.9
"""
BERT-based cybersecurity risk index using FinBERT embeddings.

PART 1: Encode all extracted Item 1A texts with ProsusAI/finbert.
PART 2: Compute BERT cosine similarity index (same LOO logic as TF-IDF version).
PART 3: Head-to-head comparison with TF-IDF cs_score.

NOTE: Filenames are TICKER_ACCESSION_Item1A.txt — fyear is resolved via the
extraction summary CSV (same as cosine_similarity_index.py) to ensure the
(ticker, fyear) mapping is identical between TF-IDF and BERT versions.

Run as:
  CUDA_VISIBLE_DEVICES=0 python3.9 -u src/analysis/bert_similarity.py
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

ROOT        = Path(__file__).resolve().parents[2]
EXTRACT_DIR = ROOT / "data/extracted_item1a_final"
SUMM_PATH   = ROOT / "data/outputs/item1a_extraction_final_summary.csv"
TRAIN_PATH  = ROOT / "data/outputs/training_sample.csv"
TFIDF_PATH  = ROOT / "data/outputs/cybersecurity_risk_index.csv"
EMB_PATH    = ROOT / "data/outputs/bert_embeddings_finbert.npy"
IDX_PATH    = ROOT / "data/outputs/bert_embeddings_index.csv"
BERT_PATH   = ROOT / "data/outputs/cybersecurity_risk_index_bert.csv"
COMP_PATH   = ROOT / "data/outputs/tfidf_vs_bert_comparison.csv"

MODEL_NAME  = "ProsusAI/finbert"
BATCH_SIZE  = 32


def accession_to_filing_year(accession: str) -> int:
    yy = int(accession.split("-")[1])
    return 2000 + yy


def load_corpus_index(train: pd.DataFrame) -> dict:
    """
    Build {(ticker, fyear): Path} index from extraction summary CSV.
    Uses same fyear resolution as the TF-IDF script:
      prefer exact filing_year match in training panel; fallback to filing_year-1.
    Skips NOCYBER files and missing paths.
    """
    print("Building corpus index from extraction summary ...", flush=True)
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
        index[key] = p

    print(f"  {len(index):,} (ticker, fyear) entries | {missing} paths missing", flush=True)
    return index


# ---------------------------------------------------------------------------
# PART 1: Generate FinBERT embeddings
# ---------------------------------------------------------------------------

def part1_generate_embeddings(index: dict) -> tuple:
    """
    Encode all corpus texts with ProsusAI/finbert.
    Returns (keys, embeddings) where embeddings is np.ndarray (N x 768).
    Saves to EMB_PATH and IDX_PATH.
    """
    print("\n=== PART 1: FinBERT Embeddings ===", flush=True)

    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)
    if device == "cuda":
        import os
        gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        print(f"  CUDA_VISIBLE_DEVICES={gpu_id}", flush=True)

    print(f"Loading model: {MODEL_NAME} ...", flush=True)
    model = SentenceTransformer(MODEL_NAME, device=device)
    print(f"  Max seq length: {model.max_seq_length}", flush=True)

    keys_ordered = sorted(index.keys())
    texts, valid_keys = [], []
    for key in keys_ordered:
        text = index[key].read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            texts.append(text)
            valid_keys.append(key)

    n = len(texts)
    print(f"Encoding {n:,} documents (batch_size={BATCH_SIZE}) ...", flush=True)

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,   # we'll normalise at similarity time
    )

    print(f"  Encoded {n:,} documents → shape {embeddings.shape}", flush=True)

    np.save(EMB_PATH, embeddings)
    print(f"  Embeddings saved → {EMB_PATH}", flush=True)

    idx_df = pd.DataFrame(
        [(t, fy, str(index[(t, fy)])) for t, fy in valid_keys],
        columns=["ticker", "fyear", "filepath"]
    )
    idx_df.to_csv(IDX_PATH, index=False)
    print(f"  Index saved → {IDX_PATH} ({len(idx_df):,} rows)", flush=True)


    return valid_keys, embeddings


def part1_load_cached() -> tuple:
    """Load pre-computed embeddings from disk."""
    print("\n=== PART 1: Loading cached FinBERT embeddings ===", flush=True)
    embeddings = np.load(EMB_PATH)
    idx_df = pd.read_csv(IDX_PATH)
    keys = list(zip(idx_df["ticker"], idx_df["fyear"]))
    print(f"  Loaded {embeddings.shape[0]:,} embeddings of dim {embeddings.shape[1]}", flush=True)
    return keys, embeddings


# ---------------------------------------------------------------------------
# PART 2: BERT cosine similarity index
# ---------------------------------------------------------------------------

def loo_ref_mean(embeddings: np.ndarray, ref_rows: list, exclude_row: int):
    remaining = [r for r in ref_rows if r != exclude_row]
    if not remaining:
        return None
    return embeddings[remaining].mean(axis=0, keepdims=True)


def part2_bert_index(keys: list, embeddings: np.ndarray, train: pd.DataFrame):
    print("\n=== PART 2: BERT Cosine Similarity Index ===", flush=True)

    # (ticker, fyear) → row index in embeddings
    vec_index = {key: i for i, key in enumerate(keys)}

    major_set = set(
        zip(train.loc[train["is_major_breach"] == True, "ticker"],
            train.loc[train["is_major_breach"] == True, "fyear"])
    )

    # year → list of embedding row indices for major-breach firms
    year_to_breach_rows = {}
    for (ticker, fyear), row_idx in vec_index.items():
        if (ticker, fyear) in major_set:
            year_to_breach_rows.setdefault(fyear, []).append(row_idx)

    all_years = sorted({fy for _, fy in keys})
    print(f"Scoring {len(all_years)} fiscal years: {all_years[0]}–{all_years[-1]}", flush=True)
    print(f"Breach reference years: {sorted(year_to_breach_rows.keys())}", flush=True)

    records = []
    skipped_no_ref = 0
    loo_count = 0

    for t in all_years:
        ref_rows, ref_year = year_to_breach_rows.get(t - 1, []), t - 1
        if not ref_rows:
            ref_rows, ref_year = year_to_breach_rows.get(t - 2, []), t - 2
        if not ref_rows:
            n_skipped = sum(1 for _, fy in keys if fy == t)
            skipped_no_ref += n_skipped
            print(f"  fyear={t}: SKIPPED — no reference breach corpus", flush=True)
            continue

        ref_mean_shared = embeddings[ref_rows].mean(axis=0, keepdims=True)

        query_keys = [(tk, fy) for (tk, fy) in keys if fy == t]
        if not query_keys:
            continue

        loo_this_year = 0
        for (ticker, fyear) in query_keys:
            query_row = vec_index[(ticker, fyear)]
            query_vec = embeddings[[query_row]]

            firm_ref_row = vec_index.get((ticker, ref_year))
            if firm_ref_row is not None and (ticker, ref_year) in major_set:
                loo_vec = loo_ref_mean(embeddings, ref_rows, firm_ref_row)
                if loo_vec is None:
                    continue
                ref_vec = loo_vec
                n_ref = len(ref_rows) - 1
                loo_this_year += 1
            else:
                ref_vec = ref_mean_shared
                n_ref = len(ref_rows)

            score = float(sk_cosine(query_vec, ref_vec)[0, 0])
            records.append({
                "ticker":       ticker,
                "fyear":        fyear,
                "cs_score_bert": round(score, 6),
                "ref_year":     ref_year,
                "n_ref_docs":   n_ref,
            })

        loo_count += loo_this_year
        loo_note = f"  [{loo_this_year} LOO]" if loo_this_year else ""
        print(f"  fyear={t}: {len(query_keys):>4} firms scored "
              f"| ref_year={ref_year}  n_ref={len(ref_rows)}{loo_note}", flush=True)

    if skipped_no_ref:
        print(f"Warning: {skipped_no_ref} firm-years skipped (no usable reference corpus)", flush=True)
    print(f"LOO corrections applied: {loo_count}", flush=True)

    out = (pd.DataFrame(records)
             .sort_values(["ticker", "fyear"])
             .reset_index(drop=True))
    out = out[out["fyear"] != 2026].reset_index(drop=True)

    print(f"\nBERT index summary:", flush=True)
    print(f"  Firm-years: {len(out):,}  |  Tickers: {out['ticker'].nunique():,}", flush=True)
    print(f"  cs_score_bert: mean={out['cs_score_bert'].mean():.4f}  "
          f"std={out['cs_score_bert'].std():.4f}  "
          f"min={out['cs_score_bert'].min():.4f}  "
          f"max={out['cs_score_bert'].max():.4f}", flush=True)

    out.to_csv(BERT_PATH, index=False)
    print(f"Saved → {BERT_PATH}", flush=True)
    return out


# ---------------------------------------------------------------------------
# PART 3: Head-to-head comparison
# ---------------------------------------------------------------------------

def part3_comparison(bert_df: pd.DataFrame, train: pd.DataFrame):
    print("\n=== PART 3: TF-IDF vs BERT Comparison ===", flush=True)

    tfidf = pd.read_csv(TFIDF_PATH)[["ticker", "fyear", "cs_score"]]
    merged = tfidf.merge(bert_df[["ticker", "fyear", "cs_score_bert"]],
                         on=["ticker", "fyear"], how="inner")
    print(f"Merged panel: {len(merged):,} firm-years "
          f"({merged['fyear'].min()}–{merged['fyear'].max()})", flush=True)

    pear_r, pear_p = pearsonr(merged["cs_score"], merged["cs_score_bert"])
    spear_r, spear_p = spearmanr(merged["cs_score"], merged["cs_score_bert"])
    print(f"\n1. Overall correlation (N={len(merged):,}):", flush=True)
    print(f"   Pearson  r = {pear_r:.4f}  (p={pear_p:.4e})", flush=True)
    print(f"   Spearman r = {spear_r:.4f}  (p={spear_p:.4e})", flush=True)

    yr = (merged.groupby("fyear")[["cs_score", "cs_score_bert"]]
                .mean()
                .round(4)
                .reset_index())
    print(f"\n2. Mean score by year:", flush=True)
    print(yr.to_string(index=False), flush=True)

    breach_col = train[["ticker", "fyear", "is_major_breach"]].copy()
    disc = merged.merge(breach_col, on=["ticker", "fyear"], how="left")
    disc["is_major_breach"] = disc["is_major_breach"].fillna(False)

    for score_col in ["cs_score", "cs_score_bert"]:
        b_mean = disc.loc[disc["is_major_breach"] == True, score_col].mean()
        nb_mean = disc.loc[disc["is_major_breach"] == False, score_col].mean()
        diff = b_mean - nb_mean
        print(f"\n3. Breach discrimination — {score_col}:", flush=True)
        print(f"   Breach mean     = {b_mean:.4f}", flush=True)
        print(f"   Non-breach mean = {nb_mean:.4f}", flush=True)
        print(f"   Breach premium  = {diff:+.4f}", flush=True)

    yr_disc = (disc.groupby(["fyear", "is_major_breach"])[["cs_score", "cs_score_bert"]]
                   .mean()
                   .unstack("is_major_breach"))
    yr_disc.columns = ["tfidf_nb", "tfidf_b", "bert_nb", "bert_b"]
    yr_disc["tfidf_premium"] = (yr_disc["tfidf_b"] - yr_disc["tfidf_nb"]).round(4)
    yr_disc["bert_premium"]  = (yr_disc["bert_b"]  - yr_disc["bert_nb"]).round(4)
    yr_disc["larger_premium"] = np.where(
        yr_disc["tfidf_premium"].abs() > yr_disc["bert_premium"].abs(),
        "TF-IDF", "BERT"
    )
    print(f"\n4. Breach premium by year (positive = breach > non-breach):", flush=True)
    print(yr_disc[["tfidf_premium", "bert_premium", "larger_premium"]].to_string(), flush=True)

    comp = merged.merge(breach_col, on=["ticker", "fyear"], how="left")
    comp["is_major_breach"] = comp["is_major_breach"].fillna(False)
    comp.to_csv(COMP_PATH, index=False)
    print(f"\nSaved → {COMP_PATH}", flush=True)


def main():
    train = pd.read_csv(TRAIN_PATH)
    train["ticker"] = train["ticker"].str.upper().str.strip()

    # PART 1
    if EMB_PATH.exists() and IDX_PATH.exists():
        print(f"Embeddings cache found at {EMB_PATH} — loading.", flush=True)
        keys, embeddings = part1_load_cached()
    else:
        index = load_corpus_index(train)
        keys, embeddings = part1_generate_embeddings(index)

    # PART 2
    bert_df = part2_bert_index(keys, embeddings, train)

    # PART 3
    part3_comparison(bert_df, train)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
