"""
Merge cybersecurity risk index to CRSP/Compustat Merged annual financials.
Constructs Florackis et al. (2023) Appendix B control variables.

Join strategy:
  1. Primary  : (ticker, fyear) direct match
  2. Fallback : (gvkey, fyear) for ticker-changed firms, using gvkey
               from training_sample.csv

Monthly CCM collapsed to annual:
  - Accounting vars : fiscal-year-end snapshot (row with max mthcaldt
                      where `at` is not null per gvkey+fyear)
  - CRSP vars       : buy-and-hold annual return and return std across
                      all months in fiscal year

Output: data/outputs/panel_merged.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[2]
CCM_PATH  = ROOT / "data/raw/crsp_compustat/crsp_compustat_required_vars.csv"
CS_PATH   = ROOT / "data/outputs/cybersecurity_risk_index.csv"
TR_PATH   = ROOT / "data/outputs/training_sample.csv"
OUT_PATH  = ROOT / "data/outputs/panel_merged.csv"

CCM_COLS = [
    "gvkey", "permno", "ticker", "fyr", "sich", "gsector",
    "mthcaldt", "fyear",
    "at", "sale", "ni", "dltt", "dlc", "lt", "ceq", "che",
    "mkvalt", "xrd", "capx", "oiadp", "dp", "txt", "xint",
    "oancf", "ebitda", "emp", "csho", "prcc_f",
    "mthret", "mthprc", "mthcap",
]


def load_ccm() -> pd.DataFrame:
    print("Loading CCM monthly file...")
    df = pd.read_csv(CCM_PATH, usecols=CCM_COLS, low_memory=False)
    df["ticker"]   = df["ticker"].str.upper().str.strip()
    df["mthcaldt"] = pd.to_datetime(df["mthcaldt"])
    df["gvkey"]    = pd.array(pd.to_numeric(df["gvkey"],  errors="coerce"), dtype="Int64")
    df["permno"]   = pd.array(pd.to_numeric(df["permno"], errors="coerce"), dtype="Int64")
    print(f"  {len(df):,} monthly rows  |  {df['ticker'].nunique():,} tickers  "
          f"|  fyear {df['fyear'].min()}-{df['fyear'].max()}")
    return df


def collapse_to_annual(ccm: pd.DataFrame) -> pd.DataFrame:
    """One row per (gvkey, fyear): accounting snapshot + CRSP aggregates."""
    print("Collapsing monthly CCM to annual...")

    # CRSP aggregates over all months in fiscal year
    def bh_return(s):
        s = s.dropna()
        return (1 + s).prod() - 1 if len(s) > 0 else np.nan

    crsp = (ccm.groupby(["gvkey", "fyear"])["mthret"]
               .agg(crsp_ret=bh_return, crsp_volat="std", crsp_n="count")
               .reset_index())

    # Accounting snapshot: last non-null `at` row per (gvkey, fyear)
    acct_cols = [
        "gvkey", "permno", "fyear", "ticker", "fyr", "sich", "gsector",
        "mthcaldt",
        "at", "sale", "ni", "dltt", "dlc", "lt", "ceq", "che",
        "mkvalt", "xrd", "capx", "oiadp", "dp", "txt", "xint",
        "oancf", "ebitda", "emp", "csho", "prcc_f",
    ]
    snap = (ccm[ccm["at"].notna()][acct_cols]
               .sort_values("mthcaldt")
               .groupby(["gvkey", "fyear"], as_index=False)
               .last())

    annual = snap.merge(crsp, on=["gvkey", "fyear"], how="left")
    print(f"  {len(annual):,} annual (gvkey, fyear) rows")
    return annual


def build_controls(df: pd.DataFrame) -> pd.DataFrame:
    at   = df["at"].replace(0, np.nan)
    ceq  = df["ceq"].replace(0, np.nan)

    df["ln_at"]     = np.log(at.clip(lower=1e-6))
    df["lev"]       = (df["dltt"].fillna(0) + df["dlc"].fillna(0)) / at
    df["roa"]       = df["oiadp"] / at          # operating ROA
    df["mtb"]       = df["mkvalt"] / ceq        # market-to-book equity
    df["cash"]      = df["che"] / at
    df["rd_miss"]   = df["xrd"].isna().astype(int)
    df["rd"]        = df["xrd"].fillna(0) / at
    df["capex"]     = df["capx"].fillna(0) / at
    df["loss"]      = (df["ni"] < 0).astype(int)
    df["profit"]    = df["oiadp"] / at
    df["ln_mkvalt"] = np.log(df["mkvalt"].clip(lower=1e-6))
    df["ret"]       = df["crsp_ret"]
    df["volat"]     = df["crsp_volat"]

    # Winsorize continuous controls at 1/99 pct
    winsor_cols = ["lev", "roa", "mtb", "cash", "rd", "capex",
                   "profit", "ret", "volat", "ln_at", "ln_mkvalt"]
    for col in winsor_cols:
        lo = df[col].quantile(0.01)
        hi = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=lo, upper=hi)

    return df


def main():
    cs = pd.read_csv(CS_PATH)
    cs["ticker"] = cs["ticker"].str.upper().str.strip()
    print(f"CS index: {len(cs):,} firm-years  |  {cs['ticker'].nunique():,} tickers")

    tr = pd.read_csv(TR_PATH)
    tr["ticker"] = tr["ticker"].str.upper().str.strip()
    tr["gvkey"]  = pd.array(
        pd.to_numeric(tr["gvkey"],  errors="coerce"), dtype="Int64")
    tr["permno"] = pd.array(
        pd.to_numeric(tr["permno"], errors="coerce"), dtype="Int64")

    # ticker → gvkey lookup from training_sample; rename to avoid conflict with CCM gvkey
    gvkey_map = (tr[tr["gvkey"].notna()]
                   .groupby("ticker")["gvkey"]
                   .first()
                   .rename("tr_gvkey")
                   .reset_index())

    ccm_monthly = load_ccm()
    annual      = collapse_to_annual(ccm_monthly)
    annual      = build_controls(annual)

    # ------------------------------------------------------------------
    # Join 1: (ticker, fyear) — direct ticker match
    # ------------------------------------------------------------------
    cs_aug = cs.merge(gvkey_map, on="ticker", how="left")

    merged1 = cs_aug.merge(
        annual.rename(columns={"ticker": "ccm_ticker"}),
        left_on=["ticker", "fyear"],
        right_on=["ccm_ticker", "fyear"],
        how="left",
    )
    matched1   = merged1["at"].notna()
    unmatched1 = ~matched1
    print(f"\nJoin 1 (ticker+fyear) : {matched1.sum():,} matched  "
          f"| {unmatched1.sum():,} unmatched")

    # ------------------------------------------------------------------
    # Join 2: (gvkey, fyear) fallback for ticker-changed firms
    # ------------------------------------------------------------------
    # Pull unmatched rows back to cs_aug columns (before join1 expansion)
    cs_unmatched = (merged1[unmatched1]
                    [cs_aug.columns.tolist()]
                    .drop_duplicates(["ticker", "fyear"])
                    .copy())
    cs_unmatched = cs_unmatched[cs_unmatched["tr_gvkey"].notna()].copy()
    cs_unmatched["gvkey"] = cs_unmatched["tr_gvkey"]

    annual_no_ticker = annual.drop(columns=["ticker"], errors="ignore")
    merged2 = cs_unmatched.merge(
        annual_no_ticker,
        on=["gvkey", "fyear"],
        how="inner",
    )
    print(f"Join 2 (gvkey+fyear)  : {len(merged2):,} recovered")

    # ------------------------------------------------------------------
    # Combine
    # ------------------------------------------------------------------
    merged1_match = merged1[matched1].copy()
    if "tr_gvkey" in merged1_match.columns:
        merged1_match = merged1_match.drop(columns=["tr_gvkey"])
    if "tr_gvkey" in merged2.columns:
        merged2 = merged2.drop(columns=["tr_gvkey"])

    keep_cols = [c for c in merged1_match.columns if c in merged2.columns]
    panel = pd.concat(
        [merged1_match[keep_cols], merged2[keep_cols]],
        ignore_index=True,
    )

    matched_keys    = set(zip(panel["ticker"], panel["fyear"]))
    all_cs_keys     = set(zip(cs["ticker"],    cs["fyear"]))
    still_unmatched = all_cs_keys - matched_keys
    print(f"Still unmatched       : {len(still_unmatched):,} firm-years "
          f"(no CCM financial data — excluded)")

    # ------------------------------------------------------------------
    # Impute mtb and ln_mkvalt nulls with industry-year median (sich)
    # ------------------------------------------------------------------
    panel["mtb_miss"] = panel["mtb"].isna().astype(int)
    n_mtb_null = panel["mtb_miss"].sum()

    for col in ("mtb", "ln_mkvalt"):
        ind_yr_med = (panel.groupby(["sich", "fyear"])[col]
                          .transform("median"))
        yr_med     = panel.groupby("fyear")[col].transform("median")
        panel[col] = panel[col].fillna(ind_yr_med).fillna(yr_med)

    n_still_null = panel[["mtb", "ln_mkvalt"]].isna().any(axis=1).sum()
    print(f"\nImputed {n_mtb_null} mtb/ln_mkvalt nulls via industry-year median "
          f"(sich+fyear); {n_still_null} remain null after year-level fallback")

    id_cols      = ["ticker", "fyear", "gvkey", "permno"]
    score_cols   = ["cs_score", "ref_year", "n_ref_docs", "thin_ref"]
    control_cols = [
        "ln_at", "lev", "roa", "mtb", "mtb_miss", "cash",
        "rd", "rd_miss", "capex", "loss", "profit",
        "ln_mkvalt", "ret", "volat",
    ]
    raw_acct = [
        "at", "sale", "ni", "dltt", "dlc", "ceq", "che",
        "mkvalt", "xrd", "capx", "oiadp", "ebitda", "emp",
    ]
    meta_cols = ["sich", "gsector", "fyr", "crsp_n"]

    out_cols = id_cols + score_cols + control_cols + raw_acct + meta_cols
    out_cols = [c for c in out_cols if c in panel.columns]
    panel    = (panel[out_cols]
                .sort_values(["ticker", "fyear"])
                .reset_index(drop=True))

    print(f"\n{'='*55}")
    print("PANEL MERGE DIAGNOSTICS")
    print(f"{'='*55}")
    n_cs   = len(cs)
    n_j1   = int(matched1.sum())
    n_j2   = len(merged2)
    n_miss = len(still_unmatched)
    print(f"CS index firm-years       : {n_cs:,}")
    print(f"  Matched  (join 1)       : {n_j1:,}  ({100*n_j1/n_cs:.1f}%)")
    print(f"  Recovered (join 2)      : {n_j2:,}  ({100*n_j2/n_cs:.1f}%)")
    print(f"  Still unmatched         : {n_miss:,}  ({100*n_miss/n_cs:.1f}%)")
    print(f"Final panel rows          : {len(panel):,}")
    print(f"Unique tickers            : {panel['ticker'].nunique():,}")
    print(f"Fiscal year range         : {panel['fyear'].min()} – {panel['fyear'].max()}")

    print(f"\nControl variable null rates (%):")
    null_rates = panel[control_cols].isnull().mean().mul(100).round(1)
    print(null_rates.to_string())

    print(f"\ncs_score summary:")
    print(panel["cs_score"].describe().round(4).to_string())

    print(f"\nFirm-years per fyear (n, mean cs_score, mean lev, mean roa):")
    yr = panel.groupby("fyear").agg(
        n        =("cs_score", "count"),
        mean_cs  =("cs_score", "mean"),
        mean_lev =("lev",      "mean"),
        mean_roa =("roa",      "mean"),
    ).round(3)
    print(yr.to_string())

    panel.to_csv(OUT_PATH, index=False)
    print(f"\nSaved → {OUT_PATH}")


if __name__ == "__main__":
    main()
