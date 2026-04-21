"""
Build training sample: firm-year panel with is_major_breach flag.

Logic follows Florackis et al. (2023, RFS):
  - Major breach = Audit Analytics record with NEWS_COVERED flag or
    proxy: NUMBER_OF_RECORDS_LOST >= 10,000 OR BREACH_COST_USD > 0.
  - Breach is assigned to fiscal year in which BREACH_DISCLOSURE_DATE falls,
    using the firm's fiscal year-end month from CRSP/CCM.
  - Panel is anchored to the extraction corpus (6,170 firm-years).

Output: data/outputs/training_sample.csv
  ticker, fyear, gvkey, permno, is_major_breach, n_breaches,
  max_records_lost, total_breach_cost_usd
"""

import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AA_PATH   = ROOT / "data/raw/audit_analytics/Audit_Analytics_Cybersecurity_Breach_Disclosures_FKEY_2004_2025_Wrds.csv"
CCM_PATH  = ROOT / "data/raw/crsp_compustat/crsp_compustat_required_vars.csv"
SUMM_PATH = ROOT / "data/outputs/item1a_extraction_final_summary.csv"
OUT_PATH  = ROOT / "data/outputs/training_sample.csv"

MAJOR_RECORDS_THRESHOLD = 10_000   # records lost >= this → major
MAJOR_COST_THRESHOLD    = 0        # any non-zero breach cost → major

# Florackis-aligned attack types: exclude "Not Disclosed" and "Misconfiguration"
# which do not represent adversarial cybersecurity events
VALID_ATTACK_TYPES = {"Unauthorized Access", "Malware", "Ransomware", "Phishing"}


def load_audit_analytics():
    print("Loading Audit Analytics...")
    cols = [
        "CYBERSECURITY_BREACH_KEY", "BEST_EDGAR_TICKER",
        "BREACH_DISCLOSURE_DATE", "BREACH_START_DATE",
        "NUMBER_OF_RECORDS_LOST", "BREACH_COST_USD",
        "TYPE_OF_ATTACK_LIST", "NAME",
    ]
    df = pd.read_csv(AA_PATH, usecols=cols, low_memory=False)
    df["BREACH_DISCLOSURE_DATE"] = pd.to_datetime(df["BREACH_DISCLOSURE_DATE"], errors="coerce")
    df["NUMBER_OF_RECORDS_LOST"]  = pd.to_numeric(df["NUMBER_OF_RECORDS_LOST"],  errors="coerce")
    df["BREACH_COST_USD"]         = pd.to_numeric(df["BREACH_COST_USD"],         errors="coerce")
    df = df.dropna(subset=["BEST_EDGAR_TICKER", "BREACH_DISCLOSURE_DATE"])
    df["BEST_EDGAR_TICKER"] = df["BEST_EDGAR_TICKER"].str.upper().str.strip()
    print(f"  {len(df):,} breach records after dropping missing ticker/date")
    return df


def load_ccm():
    print("Loading CRSP/Compustat Merged (fiscal year-end months)...")
    cols = ["tic", "gvkey", "permno", "fyear", "fyr", "mthcaldt"]
    df = pd.read_csv(CCM_PATH, usecols=cols, low_memory=False)
    df["tic"] = df["tic"].str.upper().str.strip()
    # Keep one row per (tic, fyear): take the row with the latest mthcaldt
    # to get stable gvkey/permno/fyr for that fiscal year.
    df = df.sort_values("mthcaldt").drop_duplicates(subset=["tic", "fyear"], keep="last")
    df = df[["tic", "gvkey", "permno", "fyear", "fyr"]].dropna(subset=["tic", "fyear"])
    df["fyear"] = df["fyear"].astype(int)
    df["fyr"]   = pd.to_numeric(df["fyr"], errors="coerce").fillna(12).astype(int)
    print(f"  {len(df):,} firm-year rows from CCM")
    return df


def load_corpus():
    print("Loading extraction corpus...")
    df = pd.read_csv(SUMM_PATH, usecols=["ticker", "accession", "extracted"])
    df = df[df["extracted"] == True].copy()
    df["ticker"] = df["ticker"].str.upper().str.strip()
    # Parse fiscal year from accession → use filing year as proxy.
    # Accession format: XXXXXXXXXX-YY-NNNNNN  (YY = 2-digit year)
    df["filing_year"] = df["accession"].str.extract(r"-(\d{2})-").astype(int)
    df["filing_year"] = df["filing_year"].apply(lambda y: 2000 + y if y < 100 else y)
    print(f"  {df['ticker'].nunique():,} unique tickers, {len(df):,} firm-year filings")
    return df


def assign_fiscal_year(disclosure_date: pd.Series, fyr: int) -> pd.Series:
    """
    Assign fiscal year to a breach disclosure date given fiscal year-end month.
    If disclosure_date falls on or before month fyr of year Y, the fiscal year is Y.
    Otherwise it is Y+1.
    Convention mirrors Compustat: fyr=12 means Dec fiscal year-end.
    """
    year  = disclosure_date.dt.year
    month = disclosure_date.dt.month
    return pd.Series(np.where(month <= fyr, year, year + 1),
                     index=disclosure_date.index)


def flag_major(df: pd.DataFrame) -> pd.Series:
    """True if breach meets Florackis major-breach proxy criteria."""
    large_records = df["NUMBER_OF_RECORDS_LOST"].fillna(0) >= MAJOR_RECORDS_THRESHOLD
    has_cost      = df["BREACH_COST_USD"].fillna(0) > MAJOR_COST_THRESHOLD
    return large_records | has_cost


def main():
    aa  = load_audit_analytics()
    ccm = load_ccm()
    corpus = load_corpus()

    # TYPE_OF_ATTACK_LIST is pipe-delimited e.g. "|Malware|Phishing|"
    def has_valid_attack(val):
        if pd.isna(val):
            return False
        types = {t.strip() for t in val.strip("|").split("|") if t.strip()}
        return bool(types & VALID_ATTACK_TYPES)

    n_before = len(aa)
    aa = aa[aa["TYPE_OF_ATTACK_LIST"].apply(has_valid_attack)].copy()
    print(f"\nAttack-type filter: {n_before:,} → {len(aa):,} records "
          f"({n_before - len(aa):,} dropped — Not Disclosed / Misconfiguration / other)")

    corpus_tickers = set(corpus["ticker"].unique())
    aa_in_corpus = aa[aa["BEST_EDGAR_TICKER"].isin(corpus_tickers)].copy()
    print(f"AA breaches matching corpus tickers: {len(aa_in_corpus):,} "
          f"({aa_in_corpus['BEST_EDGAR_TICKER'].nunique():,} unique tickers)")

    # modal fyr: most common fiscal year-end for each ticker
    fyr_map = (
        ccm.groupby("tic")["fyr"]
           .agg(lambda x: x.mode().iloc[0])
           .to_dict()
    )
    aa_in_corpus["fyr"] = aa_in_corpus["BEST_EDGAR_TICKER"].map(fyr_map).fillna(12).astype(int)

    aa_in_corpus["fyear"] = assign_fiscal_year(aa_in_corpus["BREACH_DISCLOSURE_DATE"],
                                                aa_in_corpus["fyr"])

    aa_in_corpus = aa_in_corpus[(aa_in_corpus["fyear"] >= 2010) &
                                 (aa_in_corpus["fyear"] <= 2026)]

    aa_in_corpus["is_major"] = flag_major(aa_in_corpus)
    print(f"Major breaches (proxy): {aa_in_corpus['is_major'].sum():,} / {len(aa_in_corpus):,}")

    breach_agg = (
        aa_in_corpus.groupby(["BEST_EDGAR_TICKER", "fyear"])
        .agg(
            n_breaches        = ("CYBERSECURITY_BREACH_KEY", "count"),
            n_major_breaches  = ("is_major", "sum"),
            max_records_lost  = ("NUMBER_OF_RECORDS_LOST", "max"),
            total_breach_cost = ("BREACH_COST_USD", "sum"),
        )
        .reset_index()
        .rename(columns={"BEST_EDGAR_TICKER": "ticker"})
    )
    breach_agg["is_major_breach"] = breach_agg["n_major_breaches"] > 0

    # Fuzzy join: exact on filing_year, fallback to filing_year-1 for non-Dec FY firms.
    # fyears 2010-2012 and 2025-2026 are outside the CCM window — unmatched by design.
    ccm_r = ccm.rename(columns={"tic": "ticker"})

    exact = corpus.merge(ccm_r, left_on=["ticker", "filing_year"],
                         right_on=["ticker", "fyear"], how="inner")
    matched_keys = set(zip(exact["ticker"], exact["filing_year"]))

    # non-Dec fiscal year firms file in the calendar year after FY ends
    unmatched_corpus = corpus[
        ~corpus.apply(lambda r: (r["ticker"], r["filing_year"]) in matched_keys, axis=1)
    ].copy()
    unmatched_corpus["fyear_try"] = unmatched_corpus["filing_year"] - 1
    fallback = unmatched_corpus.merge(
        ccm_r, left_on=["ticker", "fyear_try"], right_on=["ticker", "fyear"], how="inner"
    ).drop(columns=["fyear_try"])
    fallback_keys = set(zip(fallback["ticker"], fallback["filing_year"]))

    # out-of-window (2010-2012, 2025-2026) or OTC tickers CRSP doesn't carry
    still_unmatched = unmatched_corpus[
        ~unmatched_corpus.apply(lambda r: (r["ticker"], r["filing_year"]) in fallback_keys, axis=1)
    ].drop(columns=["fyear_try"]).copy()

    corpus_ccm = pd.concat([exact, fallback, still_unmatched], ignore_index=True)

    corpus_ccm["fyear"] = corpus_ccm["fyear"].combine_first(
        corpus_ccm["filing_year"].astype(float)
    ).astype(int)

    print(f"CCM join: {len(exact):,} exact  |  {len(fallback):,} fyear-1 fallback  "
          f"|  {len(still_unmatched):,} unmatched (out-of-window or OTC)")

    panel = corpus_ccm[["ticker", "fyear", "gvkey", "permno"]].drop_duplicates()

    panel = panel.merge(breach_agg, on=["ticker", "fyear"], how="left")
    panel["is_major_breach"]  = panel["is_major_breach"].fillna(False)
    panel["n_breaches"]       = panel["n_breaches"].fillna(0).astype(int)
    panel["n_major_breaches"] = panel["n_major_breaches"].fillna(0).astype(int)
    panel["max_records_lost"] = panel["max_records_lost"].fillna(0)
    panel["total_breach_cost"]= panel["total_breach_cost"].fillna(0)

    panel = panel.sort_values(["ticker", "fyear"]).reset_index(drop=True)

    print(f"\n=== Training Sample Summary ===")
    print(f"Total firm-years : {len(panel):,}")
    print(f"Unique tickers   : {panel['ticker'].nunique():,}")
    print(f"Breach firm-years: {(panel['n_breaches'] > 0).sum():,}")
    print(f"Major breach f-y : {panel['is_major_breach'].sum():,}")
    print(f"CCM match rate   : {panel['gvkey'].notna().mean():.1%}")
    print(f"\nBreaches by year:")
    yr = (panel.groupby("fyear")["is_major_breach"]
               .agg(["sum", "count"])
               .rename(columns={"sum": "major_breach_fy", "count": "total_fy"}))
    print(yr.to_string())

    panel.to_csv(OUT_PATH, index=False)
    print(f"\nSaved → {OUT_PATH}")


if __name__ == "__main__":
    main()
