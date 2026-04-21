"""
Publication-quality figures for CyberRisk-NLP capstone.

Figure 1 — Event study: year coefficients (base=2022) with 95% CI,
            vertical lines for base year and Dec 2023 SEC rule.
Figure 2 — cs_score time trend: mean ± 1 SE by year, breach vs non-breach,
            shaded post-2021 region.
Figure 3 — Density: cs_score distribution pre-2022 vs post-2022.

Output: data/outputs/figures/{fig1,fig2,fig3}_*.png  (300 dpi)
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

ROOT    = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "data/outputs/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

EVENT_CSV = ROOT / "data/outputs/event_study_coefs.csv"
CS_CSV    = ROOT / "data/outputs/cybersecurity_risk_index.csv"
TR_CSV    = ROOT / "data/outputs/training_sample.csv"

BLUE   = "#1a4f8a"
RED    = "#c0392b"
GRAY   = "#7f8c8d"
LGRAY  = "#ecf0f1"
SHADE  = "#fdebd0"   # post-2021 shading
FONT   = "DejaVu Sans"

plt.rcParams.update({
    "font.family":       FONT,
    "font.size":         10,
    "axes.titlesize":    12,
    "axes.titleweight":  "bold",
    "axes.labelsize":    10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.color":        "#dde1e7",
    "grid.linewidth":    0.6,
    "grid.linestyle":    "--",
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "legend.framealpha": 0.9,
    "figure.dpi":        150,
})


def fig_event_study():
    df = pd.read_csv(EVENT_CSV)
    base_mask = df["ci_lo"] == 0

    fig, ax = plt.subplots(figsize=(7, 4))

    non_base = df[~base_mask]
    ax.errorbar(
        non_base["fyear"], non_base["coef"],
        yerr=[non_base["coef"] - non_base["ci_lo"],
              non_base["ci_hi"] - non_base["coef"]],
        fmt="none", ecolor=GRAY, elinewidth=1.2, capsize=4, zorder=2,
    )

    for _, row in df.iterrows():
        c = RED if row["fyear"] >= 2023 else (GRAY if base_mask[_] else BLUE)
        marker = "D" if base_mask[_] else "o"
        ax.scatter(row["fyear"], row["coef"], color=c, s=55,
                   zorder=4, edgecolors="white", linewidths=0.6, marker=marker)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="-", zorder=1)
    ax.axvline(2022, color=GRAY, linewidth=1.0, linestyle=":", zorder=1)
    ax.text(2022, 0.001, "Base\n(2022)", ha="center", va="bottom",
            fontsize=8, color=GRAY)

    # SEC rule label uses axis-fraction coordinates to stay inside the plot
    ax.axvline(2023.92, color=RED, linewidth=1.2, linestyle="--", zorder=1, alpha=0.8)
    ax.text(0.965, 0.97, "SEC rule\nDec 2023", ha="right", va="top",
            fontsize=8, color=RED, transform=ax.transAxes)

    ax.set_xlabel("Fiscal Year")
    ax.set_ylabel("Coefficient (relative to 2022)")
    ax.set_title("Figure 1 — Event Study: Cybersecurity Risk Score\n"
                 "Relative to Base Year 2022 (Firm FE, Clustered SE)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))

    pre_patch  = mpatches.Patch(color=BLUE, label="Pre-rule (2018–2022)")
    post_patch = mpatches.Patch(color=RED,  label="Post-rule (2023–2024)")
    base_patch = mpatches.Patch(color=GRAY, label="Base year (2022)")
    ax.legend(handles=[pre_patch, post_patch, base_patch], loc="upper left")

    fig.tight_layout()
    out = FIG_DIR / "fig1_event_study.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


def fig_trend():
    cs = pd.read_csv(CS_CSV)
    tr = pd.read_csv(TR_CSV)
    tr["ticker"] = tr["ticker"].str.upper().str.strip()
    cs["ticker"] = cs["ticker"].str.upper().str.strip()

    m = cs.merge(tr[["ticker", "fyear", "is_major_breach"]],
                 on=["ticker", "fyear"], how="left")
    m["is_major_breach"] = m["is_major_breach"].fillna(False)

    # fyear 2025 has n=47 — too thin for a reliable breach group mean
    m = m[m["fyear"] <= 2024]

    yr = (m.groupby(["fyear", "is_major_breach"])["cs_score"]
           .agg(n="count", mean="mean",
                se=lambda x: x.std() / np.sqrt(len(x)))
           .reset_index())

    breach     = yr[yr["is_major_breach"] == True].set_index("fyear")
    non_breach = yr[yr["is_major_breach"] == False].set_index("fyear")

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.axvspan(2020.5, 2024.5, color=SHADE, alpha=0.55, zorder=0,
               label="Post-2021 sign-flip region")
    ax.axvline(2023.92, color=RED, linewidth=1.2, linestyle="--",
               alpha=0.85, zorder=2, label="SEC rule Dec 2023")
    ax.text(0.995, 0.97, "SEC rule\nDec 2023", ha="right", va="top",
            fontsize=7.5, color=RED, transform=ax.transAxes)

    for group, label, color, marker in [
        (non_breach, "Non-breach firms", BLUE,  "o"),
        (breach,     "Major-breach firms", RED,  "s"),
    ]:
        ax.plot(group.index, group["mean"], color=color, marker=marker,
                markersize=6, linewidth=1.8, zorder=3, label=label)
        ax.fill_between(
            group.index,
            group["mean"] - group["se"],
            group["mean"] + group["se"],
            color=color, alpha=0.15, zorder=2,
        )

    ax.set_xlabel("Fiscal Year")
    ax.set_ylabel("Mean Cosine Similarity Score")
    ax.set_title("Figure 2 — Cybersecurity Risk Score: Breach vs Non-Breach Firms\n"
                 "Mean ± 1 SE  |  Shaded region: post-2021 sign-flip period")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    ax.legend(loc="upper left")

    ax.annotate("Sign flip:\nbreach < non-breach", xy=(2021, breach.loc[2021, "mean"]),
                xytext=(2019.2, breach.loc[2021, "mean"] + 0.018),
                fontsize=8, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.0))

    fig.tight_layout()
    out = FIG_DIR / "fig2_trend_breach_vs_nonbreach.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


def fig_density():
    cs = pd.read_csv(CS_CSV)
    cs = cs[cs["fyear"].between(2014, 2024)]  # drop thin 2013/2025 tails

    pre  = cs[cs["fyear"] <  2022]["cs_score"]
    post = cs[cs["fyear"] >= 2022]["cs_score"]

    fig, ax = plt.subplots(figsize=(7, 4))

    kw = dict(ax=ax, fill=True, linewidth=1.8, clip_on=True)
    sns.kdeplot(pre,  color=BLUE, alpha=0.35, label=f"Pre-2022  (n={len(pre):,})",  **kw)
    sns.kdeplot(post, color=RED,  alpha=0.35, label=f"Post-2022 (n={len(post):,})", **kw)

    ax.axvline(pre.mean(),  color=BLUE, linewidth=1.2, linestyle="--")
    ax.axvline(post.mean(), color=RED,  linewidth=1.2, linestyle="--")
    ax.text(pre.mean()  + 0.002, ax.get_ylim()[1] * 0.88,
            f"μ={pre.mean():.3f}",  color=BLUE, fontsize=8)
    ax.text(post.mean() + 0.002, ax.get_ylim()[1] * 0.78,
            f"μ={post.mean():.3f}", color=RED,  fontsize=8)

    ax.set_xlabel("Cosine Similarity Score")
    ax.set_ylabel("Density")
    ax.set_title("Figure 3 — cs_score Distribution: Pre-2022 vs Post-2022\n"
                 "Excludes fyear 2013 (thin reference corpus) and 2025 (incomplete)")
    ax.legend()

    fig.tight_layout()
    out = FIG_DIR / "fig3_density_pre_post2022.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


def main():
    print("Generating figures...")
    fig_event_study()
    fig_trend()
    fig_density()
    print(f"\nAll figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
