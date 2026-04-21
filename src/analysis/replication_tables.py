"""
Replication of Florackis et al. (2023, RFS 36:351-407) Table 6.

Logit regression: is_major_breach(t+1) ~ cs_score(t) + controls(t)
                  + firm FE + year FE, clustered SE at firm level.
Sample: fyear 2014-2023 (cs_score year); outcome is breach status at t+1.

Three models reported:
  Model 1  — pooled logit, year FE only (no firm FE), clustered SE
  Model 2  — logit with firm + year dummies, clustered SE  [Florackis Table 6]
  Model 3  — Chamberlain conditional logit, year dummies as covariates (robustness)

Note on Model 2: logit with firm dummies has incidental parameters bias O(1/T).
With T≈10, bias is ~10% — standard caveat in finance replications.
Conditional logit (Model 3) is asymptotically unbiased but drops all firms with
no within-firm variation in the outcome (firms that never breach), so N falls sharply.

Outputs:
  data/outputs/replication_table6.csv  — coefficient table (all models)
  Printed regression tables
"""

import warnings
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalLogit
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

PYTHON = "/aul/homes/rsah003/python3.9/bin/python3.9"
ROOT   = Path(__file__).resolve().parents[2]

PANEL  = ROOT / "data/outputs/panel_merged.csv"
TRAIN  = ROOT / "data/outputs/training_sample.csv"
OUT    = ROOT / "data/outputs/replication_table6.csv"

CONTROLS = [
    "ln_at", "lev", "roa", "mtb", "mtb_miss",
    "cash", "rd", "rd_miss", "capex", "loss",
    "ln_mkvalt", "ret", "volat",
]

SAMPLE_YEARS = range(2014, 2024)   # cs_score years 2014-2023


def load_and_build() -> pd.DataFrame:
    print("Loading panel_merged.csv ...")
    panel = pd.read_csv(PANEL)
    print(f"  panel: {len(panel):,} rows, {panel['ticker'].nunique()} tickers")

    print("Loading training_sample.csv ...")
    breach = pd.read_csv(TRAIN, usecols=["ticker", "fyear", "is_major_breach"])
    breach["fyear"] = breach["fyear"].astype(int)
    breach["is_major_breach"] = breach["is_major_breach"].map(
        {True: 1, False: 0, "True": 1, "False": 0}
    ).fillna(0).astype(int)
    print(f"  training_sample: {len(breach):,} rows, {breach['is_major_breach'].sum()} major-breach firm-years")

    # t+1 outcome joined on year t: shift fyear back by 1 before merge
    breach_fwd = breach.copy()
    breach_fwd = breach_fwd.rename(columns={"is_major_breach": "breach_t1"})
    breach_fwd["fyear"] = breach_fwd["fyear"] - 1   # shift back: t+1 outcome → match on year t

    # Merge: panel at year t gets breach outcome at t+1
    df = panel.merge(breach_fwd[["ticker", "fyear", "breach_t1"]],
                     on=["ticker", "fyear"], how="left")
    df["breach_t1"] = df["breach_t1"].fillna(0).astype(int)

    df = df[df["fyear"].isin(SAMPLE_YEARS)].copy()
    print(f"\nAfter year filter (2014-2023): {len(df):,} firm-years")
    print(f"  breach_t1 = 1: {df['breach_t1'].sum()} firm-years "
          f"({df['breach_t1'].mean()*100:.1f}%)")

    needed = ["cs_score"] + CONTROLS
    before = len(df)
    df = df.dropna(subset=needed)
    print(f"  After dropping missing controls: {len(df):,} rows "
          f"(dropped {before - len(df)})")

    return df


def print_separator(title: str):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def summarize_result(label: str, coef: float, se: float, tstat: float,
                     pval: float, pseudo_r2: float, n_obs: int,
                     n_breach: int) -> dict:
    stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.10 else ""
    print(f"\n  cs_score:   {coef:+.4f}  SE={se:.4f}  t={tstat:6.2f}  "
          f"p={pval:.3f} {stars}")
    print(f"  Pseudo-R2 (McFadden): {pseudo_r2:.4f}")
    print(f"  N={n_obs:,}  |  N_breach(t+1)={n_breach}")
    return {
        "model":      label,
        "cs_score":   round(coef, 6),
        "se":         round(se, 6),
        "tstat":      round(tstat, 4),
        "pval":       round(pval, 4),
        "pseudo_r2":  round(pseudo_r2, 4),
        "n_obs":      n_obs,
        "n_breach":   n_breach,
    }


def build_X(df: pd.DataFrame, firm_fe: bool, intercept: bool = True) -> pd.DataFrame:
    """Assemble design matrix with optional firm dummies."""
    year_dummies = pd.get_dummies(df["fyear"], prefix="yr", drop_first=True)
    parts = [df[["cs_score"] + CONTROLS].reset_index(drop=True),
             year_dummies.reset_index(drop=True)]
    if firm_fe:
        firm_dummies = pd.get_dummies(df["ticker"], prefix="firm", drop_first=True)
        parts.append(firm_dummies.reset_index(drop=True))
    X = pd.concat(parts, axis=1).astype(float)
    if intercept:
        X = sm.add_constant(X, has_constant="add")
    return X


def fit_logit_clustered(y, X, groups, maxiter=1000, method="bfgs"):
    """Fit logit with clustered SE at fit time (statsmodels 0.14 API)."""
    res = sm.Logit(y, X).fit(
        maxiter=maxiter, disp=False, method=method,
        cov_type="cluster",
        cov_kwds={"groups": groups},
        warn_convergence=False,
    )
    return res


def make_varying_subsample(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows for firms that have both breach and non-breach years.
    Required for logit with firm dummies (avoids perfect separation) and
    for conditional logit. Shared by Models 1b, 2, and 3."""
    counts  = df.groupby("ticker")["breach_t1"].agg(["sum", "count"])
    varying = counts[(counts["sum"] > 0) & (counts["sum"] < counts["count"])].index
    return df[df["ticker"].isin(varying)].copy().reset_index(drop=True)


def run_model1(df: pd.DataFrame) -> dict:
    print_separator("MODEL 1 — Pooled logit | Year FE | Cluster=firm  (N=4,000)")
    print("  (No firm FE — full sample baseline)")

    y      = df["breach_t1"].values
    X      = build_X(df, firm_fe=False)
    groups = df["ticker"].values

    res   = fit_logit_clustered(y, X, groups)
    pr2   = 1 - res.llf / res.llnull
    coef  = res.params["cs_score"]
    se    = res.bse["cs_score"]
    tstat = res.tvalues["cs_score"]
    pval  = res.pvalues["cs_score"]

    return summarize_result("Model1_pooled_N4000", coef, se, tstat, pval,
                            pr2, int(res.nobs), int(y.sum()))


def run_model1b(df: pd.DataFrame, sub: pd.DataFrame) -> dict:
    print_separator("MODEL 1b — Pooled logit | Year FE | Cluster=firm  (N=853 subsample)")
    print("  Same firms as Model 2, NO firm FE.")
    print("  Isolates whether sign flip is sample-driven or firm-FE-driven.")

    y      = sub["breach_t1"].values
    X      = build_X(sub, firm_fe=False)
    groups = sub["ticker"].values

    res   = fit_logit_clustered(y, X, groups)
    pr2   = 1 - res.llf / res.llnull
    coef  = res.params["cs_score"]
    se    = res.bse["cs_score"]
    tstat = res.tvalues["cs_score"]
    pval  = res.pvalues["cs_score"]

    return summarize_result("Model1b_pooled_N853", coef, se, tstat, pval,
                            pr2, int(res.nobs), int(y.sum()))


def run_model2(df: pd.DataFrame, sub: pd.DataFrame) -> dict:
    print_separator("MODEL 2 — Logit | Firm FE + Year FE | Cluster=firm  [Florackis Table 6]")
    print("  Note: incidental parameters bias O(1/T); ~10% with T≈10")
    print("  Note: restricted to firms with within-variation in breach_t1")
    print("        (all-zero firms cause perfect separation — no information)")

    n_dropped = df["ticker"].nunique() - sub["ticker"].nunique()

    print(f"  Firms kept: {sub['ticker'].nunique()} | dropped (no variation): {n_dropped}")
    print(f"  Sub-sample: {len(sub):,} obs | breach_t1=1: {sub['breach_t1'].sum()}")

    y      = sub["breach_t1"].values
    X      = build_X(sub, firm_fe=True)
    groups = sub["ticker"].values

    print(f"  Design matrix: {X.shape[0]} obs × {X.shape[1]} vars "
          f"(includes {sub['ticker'].nunique()-1} firm dummies)")

    res   = fit_logit_clustered(y, X, groups, maxiter=500)
    pr2   = 1 - res.llf / res.llnull
    coef  = res.params["cs_score"]
    se    = res.bse["cs_score"]
    tstat = res.tvalues["cs_score"]
    pval  = res.pvalues["cs_score"]

    print("\n  Selected controls (clustered SE):")
    for v in ["ln_at", "lev", "roa", "loss"]:
        if v in res.params:
            c = res.params[v]; s = res.bse[v]
            t = res.tvalues[v]; p = res.pvalues[v]
            st = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            print(f"    {v:<14} {c:+.4f}  SE={s:.4f}  t={t:6.2f}  p={p:.3f} {st}")

    return summarize_result("Model2_firmFE_yearFE", coef, se, tstat, pval,
                            pr2, int(res.nobs), int(y.sum()))


def run_model3(df: pd.DataFrame, sub: pd.DataFrame) -> dict:
    print_separator("MODEL 3 — Conditional logit (Chamberlain) | Year dummies | Default SE")
    print("  SE: default (not clustered — ConditionalLogit has no public cluster API)")

    print(f"  Firms: {sub['ticker'].nunique()} | obs: {len(sub):,} | breach_t1=1: {sub['breach_t1'].sum()}")

    if len(sub) < 50 or sub["breach_t1"].sum() < 5:
        print("  WARNING: sub-sample too small for reliable conditional logit.")
        return {
            "model": "Model3_clogit", "cs_score": np.nan, "se": np.nan,
            "tstat": np.nan, "pval": np.nan, "pseudo_r2": np.nan,
            "n_obs": len(sub), "n_breach": int(sub["breach_t1"].sum()),
        }

    year_dummies = pd.get_dummies(sub["fyear"], prefix="yr", drop_first=True)
    # ConditionalLogit must not have an intercept
    X_clogit = pd.concat(
        [sub[["cs_score"] + CONTROLS].reset_index(drop=True),
         year_dummies.reset_index(drop=True)],
        axis=1
    ).astype(float)

    groups = sub["ticker"].values
    y      = sub["breach_t1"].values

    model = ConditionalLogit(y, X_clogit, groups=groups)
    res   = model.fit(maxiter=300, disp=False)

    coef  = res.params["cs_score"]
    se    = res.bse["cs_score"]
    tstat = res.tvalues["cs_score"]
    pval  = res.pvalues["cs_score"]
    # ConditionalLogit has no llnull (conditions out intercept); use scaled deviance
    # as a rough pseudo-R2: 1 - llf / ll_intercept_only (fitted on same subsample)
    try:
        null_res = sm.Logit(y, np.ones(len(y))).fit(disp=False, warn_convergence=False)
        pr2 = 1 - res.llf / null_res.llf
    except Exception:
        pr2 = np.nan

    return summarize_result("Model3_clogit", coef, se, tstat, pval,
                            pr2, int(res.nobs), int(y.sum()))


def print_summary(results: list):
    print_separator("SUMMARY TABLE — Florackis Table 6 Replication")
    header = f"{'Model':<28} {'cs_score':>9} {'SE':>8} {'t':>7} {'p':>7} {'PseudoR2':>9} {'N':>6} {'N_br':>5}"
    print(header)
    print("-" * len(header))
    for r in results:
        cs   = f"{r['cs_score']:+.4f}" if not np.isnan(r['cs_score']) else "  NaN  "
        se   = f"{r['se']:.4f}"        if not np.isnan(r['se'])       else "  NaN  "
        t    = f"{r['tstat']:7.2f}"    if not np.isnan(r['tstat'])    else "    NaN"
        p    = f"{r['pval']:7.3f}"     if not np.isnan(r['pval'])     else "    NaN"
        pr2  = f"{r['pseudo_r2']:.4f}" if not np.isnan(r['pseudo_r2']) else "  NaN  "
        print(f"  {r['model']:<26} {cs:>9} {se:>8} {t} {p} {pr2:>9} {r['n_obs']:>6} {r['n_breach']:>5}")


def main():
    print("=" * 65)
    print("  Florackis et al. (2023) Table 6 Replication")
    print("  DV: is_major_breach(t+1) | IV: cs_score(t)")
    print("  Sample: fyear 2014-2023")
    print("=" * 65)

    df  = load_and_build()
    sub = make_varying_subsample(df)
    print(f"\nVarying subsample (shared by Models 1b/2/3): "
          f"{sub['ticker'].nunique()} firms, {len(sub):,} obs")

    results = []
    results.append(run_model1(df))
    results.append(run_model1b(df, sub))
    results.append(run_model2(df, sub))

    try:
        results.append(run_model3(df, sub))
    except Exception as e:
        print(f"\n  Model 3 failed: {e}")
        results.append({
            "model": "Model3_clogit", "cs_score": np.nan, "se": np.nan,
            "tstat": np.nan, "pval": np.nan, "pseudo_r2": np.nan,
            "n_obs": 0, "n_breach": 0,
        })

    print_summary(results)

    pd.DataFrame(results).to_csv(OUT, index=False)
    print(f"\nResults written to {OUT}")

    # Interpretation
    m2 = next(r for r in results if r["model"] == "Model2_firmFE_yearFE")
    print("\nINTERPRETATION (Model 2 — Florackis spec):")
    direction = "positive" if m2["cs_score"] > 0 else "negative"
    sig = "significant" if m2["pval"] < 0.05 else "not significant"
    print(f"  cs_score coefficient is {direction} ({m2['cs_score']:+.4f}), "
          f"{sig} at 5% (p={m2['pval']:.3f}).")
    if m2["cs_score"] > 0 and m2["pval"] < 0.05:
        print("  Consistent with Florackis: higher disclosure similarity → higher breach risk next year.")
    elif m2["cs_score"] < 0 and m2["pval"] < 0.05:
        print("  Sign reversal vs. Florackis: possible boilerplate convergence artifact "
              "(consistent with post-2021 sign flip finding).")
    else:
        print("  Weak/null result: cs_score does not significantly predict t+1 breach.")
        print("  Possible causes: sample extension to 2024+, post-rule disclosure convergence,")
        print("  or the known post-2021 sign flip compressing the signal.")


if __name__ == "__main__":
    main()
