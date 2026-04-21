"""
Pre/post SEC Dec 2023 cybersecurity disclosure rule analysis.
Uses panel_merged.csv (firm+year FE, clustered SE at firm level).

Models
------
1. Baseline DiD
   cs_score ~ post + controls + firm_FE + year_FE
   post = 1 if fyear >= 2024 (first full fiscal year under the rule)

2. Event study
   cs_score ~ d2018 + ... + d2021 + d2023 + d2024 + controls + firm_FE
   Sample: fyear 2018-2024  |  base year: 2022 (omitted)
   Year FE absorbed by explicit dummies; firm FE via EntityEffects.

3. Breach sign-flip test
   cs_score ~ breach + post2021 + breach*post2021 + controls + firm_FE + year_FE
   post2021 = 1 if fyear >= 2021 (when breach < non-breach gap first appears)
   Tests whether the breach premium is statistically different post-2021.
   Note: within-firm variation in breach status is limited (133/4745 firm-years
   are breach); interpret the interaction as primarily cross-sectional.

Outputs
-------
  data/outputs/event_study_coefs.csv   — event study point estimates + CI
  Printed regression tables for all three models
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*absorbed.*")

ROOT      = Path(__file__).resolve().parents[2]
PANEL     = ROOT / "data/outputs/panel_merged.csv"
TR_PATH   = ROOT / "data/outputs/training_sample.csv"
EVENT_OUT = ROOT / "data/outputs/event_study_coefs.csv"

CONTROLS = [
    "ln_at", "lev", "roa", "mtb", "mtb_miss", "cash",
    "rd", "rd_miss", "capex", "loss",
    "ln_mkvalt", "ret", "volat",
]

EVENT_YEARS = [2018, 2019, 2020, 2021, 2023, 2024]  # 2022 omitted as base
BASE_YEAR   = 2022


def fmt_coef(res, params, label_width=26):
    """Print a compact coefficient table from a linearmodels result."""
    rows = []
    for p in params:
        if p not in res.params.index:
            continue
        coef = res.params[p]
        se   = res.std_errors[p]
        t    = res.tstats[p]
        pv   = res.pvalues[p]
        stars = ("***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else "   ")
        rows.append(f"  {p:<{label_width}} {coef:>9.4f}  ({se:.4f})  t={t:6.2f}  {stars}")
    for r in rows:
        print(r)


def run_did(data: pd.DataFrame) -> object:
    """
    Model 1: baseline before/after — firm FE only, clustered SE.
    post = 1 if fyear >= 2024.
    Year FE intentionally excluded: post is a year-level dummy and would
    be perfectly collinear with time effects. Firm FE absorbs time-invariant
    heterogeneity; post captures the within-firm level shift post-rule.
    """
    print("\n" + "="*60)
    print("MODEL 1 — Before/after (firm FE only, cluster=firm)")
    print(f"  post = 1 if fyear >= 2024  |  n={len(data):,}")
    print("  Note: year FE omitted — post collinear with time effects")
    print("="*60)

    pdata = data.set_index(["ticker", "fyear"])
    X = pdata[["post"] + CONTROLS].copy()

    mod = PanelOLS(
        dependent=pdata["cs_score"],
        exog=X,
        entity_effects=True,
        time_effects=False,
        drop_absorbed=True,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)

    fmt_coef(res, ["post"] + CONTROLS)
    print(f"\n  R²-within={res.rsquared_within:.4f}  "
          f"F={res.f_statistic.stat:.2f}(p={res.f_statistic.pval:.4f})  "
          f"N={int(res.nobs):,}  entities={res.entity_info['total']:,}")
    return res


def run_event_study(data: pd.DataFrame) -> pd.DataFrame:
    """Model 2: event study 2018-2024, base=2022, firm FE."""
    sample = data[data["fyear"].between(2018, 2024)].copy()

    print("\n" + "="*60)
    print(f"MODEL 2 — Event study (base={BASE_YEAR}, firm FE, cluster=firm)")
    print(f"  Sample: fyear 2018-2024  |  n={len(sample):,}")
    print("="*60)

    for yr in EVENT_YEARS:
        sample[f"d{yr}"] = (sample["fyear"] == yr).astype(float)

    dummy_cols = [f"d{yr}" for yr in EVENT_YEARS]
    pdata = sample.set_index(["ticker", "fyear"])
    X = pdata[dummy_cols + CONTROLS].copy()

    mod = PanelOLS(
        dependent=pdata["cs_score"],
        exog=X,
        entity_effects=True,
        drop_absorbed=True,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)

    fmt_coef(res, dummy_cols)
    print(f"\n  R²-within={res.rsquared_within:.4f}  "
          f"N={int(res.nobs):,}  entities={res.entity_info['total']:,}")

    rows = []
    for yr in sorted(EVENT_YEARS + [BASE_YEAR]):
        col = f"d{yr}"
        if yr == BASE_YEAR:
            rows.append({"fyear": yr, "coef": 0.0, "se": 0.0, "ci_lo": 0.0, "ci_hi": 0.0})
        else:
            coef = res.params[col]
            se   = res.std_errors[col]
            rows.append({
                "fyear": yr,
                "coef":  round(coef, 6),
                "se":    round(se,   6),
                "ci_lo": round(coef - 1.96 * se, 6),
                "ci_hi": round(coef + 1.96 * se, 6),
            })
    coef_df = pd.DataFrame(rows)
    coef_df.to_csv(EVENT_OUT, index=False)
    print(f"\n  Event study coefs saved → {EVENT_OUT}")

    print(f"\n  {'fyear':>6}  {'coef':>8}  {'se':>7}  {'95% CI':<22}  sig")
    for _, row in coef_df.iterrows():
        if row["fyear"] == BASE_YEAR:
            print(f"  {int(row['fyear']):>6}  {'(base)':>8}")
            continue
        lo, hi  = row["ci_lo"], row["ci_hi"]
        sig     = "***" if abs(row["coef"]/row["se"]) > 2.576 else \
                  "**"  if abs(row["coef"]/row["se"]) > 1.960 else \
                  "*"   if abs(row["coef"]/row["se"]) > 1.645 else ""
        print(f"  {int(row['fyear']):>6}  {row['coef']:>8.4f}  {row['se']:>7.4f}"
              f"  [{lo:.4f}, {hi:.4f}]  {sig}")
    return coef_df


def run_signflip_test(data: pd.DataFrame) -> object:
    """
    Model 3: test whether breach premium inverts post-2021.
    cs_score ~ breach + post2021 + breach*post2021 + controls + firm_FE + year_FE
    Key coefficient: breach_x_post2021 (interaction term).
    """
    print("\n" + "="*60)
    print("MODEL 3 — Breach sign-flip interaction test (firm + year FE)")
    print("  post2021 = 1 if fyear >= 2021")
    print(f"  Breach firm-years: {data['breach'].sum():,} / {len(data):,}")
    print("="*60)

    pdata = data.set_index(["ticker", "fyear"])
    X = pdata[["breach", "post2021", "breach_x_post2021"] + CONTROLS].copy()

    mod = PanelOLS(
        dependent=pdata["cs_score"],
        exog=X,
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)

    fmt_coef(res, ["breach", "post2021", "breach_x_post2021"])
    print(f"\n  R²-within={res.rsquared_within:.4f}  "
          f"N={int(res.nobs):,}  entities={res.entity_info['total']:,}")

    try:
        wald = res.wald_test("breach_x_post2021 = 0")
        print(f"\n  Wald test (H0: interaction=0): "
              f"F={wald.stat:.3f}  p={wald.pval:.4f}")
    except Exception as e:
        print(f"  (Wald test skipped: {e})")

    print("\n  Descriptive: mean cs_score by breach status and period")
    ctx = data.copy()
    ctx["period"] = np.where(ctx["fyear"] < 2021, "pre-2021", "post-2021")
    tbl = (ctx.groupby(["period", "breach"])["cs_score"]
              .agg(n="count", mean="mean")
              .round(4))
    print(tbl.to_string())

    return res


def main():
    df = pd.read_csv(PANEL)
    df["ticker"] = df["ticker"].str.upper().str.strip()

    tr = pd.read_csv(TR_PATH)
    tr["ticker"] = tr["ticker"].str.upper().str.strip()

    df = df.merge(
        tr[["ticker", "fyear", "is_major_breach"]],
        on=["ticker", "fyear"],
        how="left",
    )
    df["is_major_breach"] = df["is_major_breach"].fillna(False).astype(bool)

    print(f"Panel: {len(df):,} firm-years | {df['ticker'].nunique():,} firms "
          f"| fyear {df['fyear'].min()}-{df['fyear'].max()}")
    print(f"Breach firm-years: {df['is_major_breach'].sum():,}")

    df["post"]              = (df["fyear"] >= 2024).astype(float)
    df["post2021"]          = (df["fyear"] >= 2021).astype(float)
    df["breach"]            = df["is_major_breach"].astype(float)
    df["breach_x_post2021"] = df["breach"] * df["post2021"]

    # Exclude fyear 2025 (n=35, thin coverage) and fyear 2013 (thin_ref)
    full = df[df["fyear"].between(2014, 2024)].copy()
    print(f"Analysis sample (fyear 2014-2024): {len(full):,} firm-years")

    run_did(full)
    run_event_study(full)
    run_signflip_test(full)

    print("\nDone.")


if __name__ == "__main__":
    main()
