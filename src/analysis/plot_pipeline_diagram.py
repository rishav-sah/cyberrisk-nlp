import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_PATH = "data/outputs/pipeline_diagram.png"

C = {
    'source_sec':    '#1D4ED8',   # blue   – SEC sources
    'source_fin':    '#047857',   # green  – financial data
    'source_breach': '#B45309',   # amber  – breach data
    'proc':          '#6D28D9',   # purple – processing
    'output':        '#0F172A',   # dark   – outputs
    'bg_source':     '#EFF6FF',
    'bg_fin':        '#ECFDF5',
    'bg_breach':     '#FFFBEB',
    'bg_proc':       '#F5F3FF',
    'bg_output':     '#F1F5F9',
    'arrow':         '#64748B',
    'white':         '#FFFFFF',
}


def rounded_box(ax, x, y, w, h, fc, ec, lw=1.4, radius=0.04, zorder=3):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle=f"round,pad={radius}",
                         facecolor=fc, edgecolor=ec,
                         linewidth=lw, zorder=zorder)
    ax.add_patch(box)
    return box


def label(ax, x, y, text, size=8, color='#0F172A', bold=False, ha='center', va='center'):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size,
            color=color,
            fontweight='bold' if bold else 'normal',
            zorder=5, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color='#64748B', lw=1.5, arrowsize=10):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, mutation_scale=arrowsize),
                zorder=4)


def main():
    fig, ax = plt.subplots(figsize=(20, 10))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10)
    ax.axis('off')
    fig.patch.set_facecolor('#F8FAFC')
    ax.set_facecolor('#F8FAFC')

    X_SRC  = 2.8    # data sources
    X_PROC = 8.0    # extraction / processing
    X_IDX  = 13.0   # indices / merged
    X_OUT  = 17.6   # final outputs

    BW = 3.8        # box width for sources
    PW = 3.6        # box width for processing
    OW = 3.6        # box width for outputs

    for xc, txt, clr in [
        (X_SRC,  'DATA SOURCES',    '#1E3A5F'),
        (X_PROC, 'PROCESSING',      '#3B0764'),
        (X_IDX,  'INDICES & MERGE', '#064E3B'),
        (X_OUT,  'ANALYSIS OUTPUT', '#1E3A5F'),
    ]:
        ax.text(xc, 9.55, txt, ha='center', va='center',
                fontsize=9, fontweight='bold', color=clr,
                style='normal', zorder=5)
        ax.plot([xc - 1.6, xc + 1.6], [9.32, 9.32],
                color=clr, lw=1.2, zorder=4)

    # ══════════════════════════════════════════════════════════════════════════
    # SOURCE BOXES
    # ══════════════════════════════════════════════════════════════════════════

    # 1. SEC EDGAR 10-K
    Y_10K = 7.8
    rounded_box(ax, X_SRC, Y_10K, BW, 1.3, C['bg_source'], C['source_sec'])
    label(ax, X_SRC, Y_10K+0.35, 'SEC EDGAR — 10-K Filings', size=9,
          color=C['source_sec'], bold=True)
    label(ax, X_SRC, Y_10K+0.0,  '8,328 filings  |  551 tickers  |  2010–2026', size=7.5)
    label(ax, X_SRC, Y_10K-0.35, 'Item 1A: Risk Factor disclosures', size=7.5,
          color='#374151')

    # 2. SEC EDGAR 8-K
    Y_8K = 5.9
    rounded_box(ax, X_SRC, Y_8K, BW, 1.3, C['bg_source'], C['source_sec'])
    label(ax, X_SRC, Y_8K+0.35, 'SEC EDGAR — 8-K Filings', size=9,
          color=C['source_sec'], bold=True)
    label(ax, X_SRC, Y_8K+0.0,  '26,943 filings  |  541 tickers  |  2022–2026', size=7.5)
    label(ax, X_SRC, Y_8K-0.35, 'Item 1.05 cyber disclosures (post-Dec 2023)', size=7.5,
          color='#374151')

    # 3. Audit Analytics
    Y_AA = 4.1
    rounded_box(ax, X_SRC, Y_AA, BW, 1.3, C['bg_breach'], C['source_breach'])
    label(ax, X_SRC, Y_AA+0.35, 'Audit Analytics — Cybersecurity', size=9,
          color=C['source_breach'], bold=True)
    label(ax, X_SRC, Y_AA+0.0,  '1,387 breach records  |  2004–2025', size=7.5)
    label(ax, X_SRC, Y_AA-0.35, 'Breach date, cost, attack type, ticker', size=7.5,
          color='#374151')

    # 4. CRSP / Compustat
    Y_CCM = 2.2
    rounded_box(ax, X_SRC, Y_CCM, BW, 1.5, C['bg_fin'], C['source_fin'])
    label(ax, X_SRC, Y_CCM+0.50, 'CRSP / Compustat Merged (CCM)', size=9,
          color=C['source_fin'], bold=True)
    label(ax, X_SRC, Y_CCM+0.15, '510,140 rows  |  fyear 2013–2025', size=7.5)
    label(ax, X_SRC, Y_CCM-0.20, 'Compustat Annual: 85,007 rows', size=7.5,
          color='#374151')
    label(ax, X_SRC, Y_CCM-0.50, 'CRSP Monthly v2: 767,463 rows', size=7.5,
          color='#374151')

    # ══════════════════════════════════════════════════════════════════════════
    # PROCESSING BOXES
    # ══════════════════════════════════════════════════════════════════════════

    # P1. Item 1A Extraction
    Y_P1 = 7.8
    rounded_box(ax, X_PROC, Y_P1, PW, 2.1, C['bg_proc'], C['proc'])
    label(ax, X_PROC, Y_P1+0.72, 'Item 1A Extraction Pipeline', size=9,
          color=C['proc'], bold=True)
    label(ax, X_PROC, Y_P1+0.32, 'Tier 1: Item 1A regex on 10-K block', size=7.5)
    label(ax, X_PROC, Y_P1+0.02, 'Tier 2: RISK FACTORS heading (MCD-style)', size=7.5)
    label(ax, X_PROC, Y_P1-0.28, 'Tier 3: Full-file fallback (3 MB truncation)', size=7.5)
    label(ax, X_PROC, Y_P1-0.62, 'Cyber filter: Florackis keywords + 10-sent window', size=7.5,
          color='#374151')
    label(ax, X_PROC, Y_P1-0.88, '→ 6,170 usable (74.1%)  |  ok/fallback/toc_only', size=7,
          color=C['proc'])

    # P2. 8-K NLP / Keyword tagging
    Y_P2 = 5.35
    rounded_box(ax, X_PROC, Y_P2, PW, 1.5, C['bg_proc'], C['proc'])
    label(ax, X_PROC, Y_P2+0.48, '8-K Cyber Keyword Tagging', size=9,
          color=C['proc'], bold=True)
    label(ax, X_PROC, Y_P2+0.12, 'Item 1.05 flag  +  cyber keyword scan', size=7.5)
    label(ax, X_PROC, Y_P2-0.22, '4,922 cyber-keyword hits  |  19 Item 1.05 filings', size=7.5)
    label(ax, X_PROC, Y_P2-0.52, '→ pre/post Dec 2023 rule indicator', size=7,
          color=C['proc'])

    # P3. Breach merge
    Y_P3 = 3.75
    rounded_box(ax, X_PROC, Y_P3, PW, 1.3, C['bg_proc'], C['source_breach'])
    label(ax, X_PROC, Y_P3+0.38, 'Breach Record Matching', size=9,
          color=C['source_breach'], bold=True)
    label(ax, X_PROC, Y_P3+0.04, 'Ticker match on filing year  |  LOO correction', size=7.5)
    label(ax, X_PROC, Y_P3-0.32, '→ is_major_breach flag  |  130 LOO corrections', size=7,
          color=C['source_breach'])

    # P4. Financial feature build
    Y_P4 = 2.25
    rounded_box(ax, X_PROC, Y_P4, PW, 1.3, C['bg_fin'], C['source_fin'])
    label(ax, X_PROC, Y_P4+0.38, 'Financial Feature Construction', size=9,
          color=C['source_fin'], bold=True)
    label(ax, X_PROC, Y_P4+0.04, 'gvkey/permno join  |  leverage, size, ROA, MTB', size=7.5)
    label(ax, X_PROC, Y_P4-0.32, '→ firm-year panel  |  fyear 2013–2025', size=7,
          color=C['source_fin'])

    # ══════════════════════════════════════════════════════════════════════════
    # INDEX / MERGE BOX
    # ══════════════════════════════════════════════════════════════════════════

    Y_IDX = 6.0
    rounded_box(ax, X_IDX, Y_IDX, 3.4, 4.6, '#F0FDF4', '#047857', lw=1.8)
    label(ax, X_IDX, Y_IDX+1.95, 'TF-IDF Cosine Similarity Index', size=9,
          color='#047857', bold=True)
    label(ax, X_IDX, Y_IDX+1.58, '4,876 firm-years  |  551 tickers', size=7.5)
    label(ax, X_IDX, Y_IDX+1.22, 'Florackis (2023) replication', size=7.5, color='#374151')

    # divider
    ax.plot([X_IDX - 1.5, X_IDX + 1.5], [Y_IDX + 0.92, Y_IDX + 0.92],
            color='#D1FAE5', lw=1.0, zorder=4)

    label(ax, X_IDX, Y_IDX+0.62, 'FinBERT Similarity Index', size=9,
          color='#1D4ED8', bold=True)
    label(ax, X_IDX, Y_IDX+0.25, '5,670 × 768 embeddings  |  Pearson r = 0.24', size=7.5)
    label(ax, X_IDX, Y_IDX-0.12, 'ProsusAI/finbert  |  GPU A100', size=7.5, color='#374151')

    ax.plot([X_IDX - 1.5, X_IDX + 1.5], [Y_IDX - 0.45, Y_IDX - 0.45],
            color='#D1FAE5', lw=1.0, zorder=4)

    label(ax, X_IDX, Y_IDX-0.75, 'Panel Merge', size=9,
          color='#047857', bold=True)
    label(ax, X_IDX, Y_IDX-1.10, '4,742 firm-years after CCM merge', size=7.5)
    label(ax, X_IDX, Y_IDX-1.45, '134 unmatched (CCM starts 2015)', size=7.5, color='#374151')
    label(ax, X_IDX, Y_IDX-1.82, 'cs_score + financials + breach flag', size=7.5, color='#374151')

    # ══════════════════════════════════════════════════════════════════════════
    # OUTPUT BOXES
    # ══════════════════════════════════════════════════════════════════════════

    outputs = [
        (8.8,  'Florackis Table 6\nReplication',
               'Logit: cs_score → breach(t+1)\ncoef = −15.9, p = 0.03 **'),
        (7.1,  'Pre/Post SEC Rule\nAnalysis',
               'Post-rule shift: +0.052 (t=23.9)\nTrend acceleration, not sharp break'),
        (5.35, 'Sign Flip Finding\n(Post-2021)',
               'Breach < non-breach post-2021\nBoilerplate convergence hypothesis'),
        (3.6,  'Breach Prediction\nBenchmark',
               'Best PR-AUC: 0.043 vs 0.029 null\nNegative result: text ≠ breach signal'),
    ]

    for yc, title, detail in outputs:
        rounded_box(ax, X_OUT, yc, OW, 1.35, C['bg_output'], '#334155', lw=1.2)
        label(ax, X_OUT, yc + 0.38, title, size=8.5, color='#1E3A5F', bold=True)
        label(ax, X_OUT, yc - 0.20, detail, size=7, color='#475569')

    # ══════════════════════════════════════════════════════════════════════════
    # ARROWS  source → processing
    # ══════════════════════════════════════════════════════════════════════════
    # 10-K → extraction
    arrow(ax, X_SRC + BW/2, Y_10K, X_PROC - PW/2, Y_P1,
          color=C['source_sec'])
    # 8-K → 8K processing
    arrow(ax, X_SRC + BW/2, Y_8K, X_PROC - PW/2, Y_P2,
          color=C['source_sec'])
    # Audit → breach merge
    arrow(ax, X_SRC + BW/2, Y_AA, X_PROC - PW/2, Y_P3,
          color=C['source_breach'])
    # CCM → financial features
    arrow(ax, X_SRC + BW/2, Y_CCM, X_PROC - PW/2, Y_P4,
          color=C['source_fin'])

    # ── processing → index/merge ──────────────────────────────────────────────
    arrow(ax, X_PROC + PW/2, Y_P1, X_IDX - 1.7, Y_IDX + 1.58,
          color=C['proc'])
    arrow(ax, X_PROC + PW/2, Y_P2, X_IDX - 1.7, Y_IDX + 0.62,
          color=C['proc'])
    arrow(ax, X_PROC + PW/2, Y_P3, X_IDX - 1.7, Y_IDX - 0.75,
          color=C['source_breach'])
    arrow(ax, X_PROC + PW/2, Y_P4, X_IDX - 1.7, Y_IDX - 1.45,
          color=C['source_fin'])

    # ── index → outputs ───────────────────────────────────────────────────────
    out_ys = [y for y, _, _ in outputs]
    for oy in out_ys:
        arrow(ax, X_IDX + 1.7, Y_IDX, X_OUT - OW/2, oy,
              color='#334155', lw=1.2, arrowsize=9)

    # ══════════════════════════════════════════════════════════════════════════
    # TITLE
    # ══════════════════════════════════════════════════════════════════════════
    ax.text(10.0, 9.85, 'CyberRisk-NLP — Data & Analysis Pipeline',
            ha='center', va='center', fontsize=13, fontweight='bold',
            color='#0F172A', zorder=5)
    ax.text(10.0, 9.62, 'Replicating Florackis et al. (2023, RFS 36:351–407)  ·  Novel: Pre/Post SEC Dec 2023 Rule Analysis',
            ha='center', va='center', fontsize=8, color='#64748B', zorder=5)

    # ══════════════════════════════════════════════════════════════════════════
    # LEGEND
    # ══════════════════════════════════════════════════════════════════════════
    legend_items = [
        (C['source_sec'],    C['bg_source'],  'SEC EDGAR data'),
        (C['source_breach'], C['bg_breach'],  'Breach / event data'),
        (C['source_fin'],    C['bg_fin'],     'Financial data (CRSP/Compustat)'),
        (C['proc'],          C['bg_proc'],    'NLP processing step'),
    ]
    lx, ly = 0.18, 1.05
    for i, (ec, fc, txt) in enumerate(legend_items):
        bx = lx + i * 3.85
        rounded_box(ax, bx + 0.55, ly, 0.35, 0.32, fc, ec, lw=1.2, radius=0.025)
        ax.text(bx + 0.82, ly, txt, ha='left', va='center',
                fontsize=7.5, color='#374151', zorder=5)

    plt.tight_layout(pad=0.3)
    plt.savefig(OUT_PATH, dpi=200, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print(f"Saved → {OUT_PATH}")


if __name__ == '__main__':
    import os
    os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    main()
