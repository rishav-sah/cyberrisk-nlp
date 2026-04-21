import csv
import re
from collections import defaultdict
import sys
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

DATA_PATH = "data/outputs/item1a_extraction_final_summary.csv"
OUT_PATH  = "data/outputs/usable_rate_by_year.png"


def parse_year(accession: str):
    m = re.match(r'\d+[-_](\d{2})[-_]\d+', accession)
    if not m:
        return None
    yy = int(m.group(1))
    return 2000 + yy if yy >= 0 else None


def load_data(path: str):
    total  = defaultdict(int)
    usable = defaultdict(int)
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            yr = parse_year(row['accession'])
            if yr is None:
                continue
            total[yr] += 1
            if row['extracted'].strip().lower() == 'true':
                usable[yr] += 1
    return total, usable


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))

    total, usable = load_data(DATA_PATH)

    years = sorted(y for y in total if 2010 <= y <= 2026)
    rates = [100 * usable[y] / total[y] for y in years]
    counts_total  = [total[y]  for y in years]
    counts_usable = [usable[y] for y in years]

    print(f"{'Year':>6}  {'Total':>6}  {'Usable':>7}  {'Rate %':>7}")
    for y, t, u, r in zip(years, counts_total, counts_usable, rates):
        print(f"{y:>6}  {t:>6}  {u:>7}  {r:>7.1f}")

    fig, ax = plt.subplots(figsize=(10, 5))

    BAR_COLOR   = '#2563EB'   # blue
    ANNOT_COLOR = '#1e3a5f'
    THRESH_COLOR = '#DC2626'  # red dashed line at 70%

    x = np.arange(len(years))
    bars = ax.bar(x, rates, width=0.65, color=BAR_COLOR, zorder=3,
                  edgecolor='white', linewidth=0.4)

    for i, (bar, u, t, r) in enumerate(
            zip(bars, counts_usable, counts_total, rates)):
        va = 'bottom' if r < 10 else 'top'
        ypos = bar.get_height() + 1.2 if r < 10 else bar.get_height() - 2.5
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f'{u}/{t}', ha='center', va='bottom' if r < 10 else 'top',
                fontsize=7, color=ANNOT_COLOR, fontweight='bold')

    ax.axhline(70, color=THRESH_COLOR, linewidth=1.2, linestyle='--',
               zorder=4, label='70 % threshold')

    if 2024 in years:
        rule_x = years.index(2024) - 0.5
        ax.axvline(rule_x, color='#6B7280', linewidth=1.0, linestyle=':',
                   zorder=4, label='Dec 2023 SEC rule')
        ax.text(rule_x + 0.08, 5, 'SEC rule\n(Dec 2023)',
                fontsize=7.5, color='#6B7280', va='bottom')

    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years], fontsize=9)
    ax.set_yticks(range(0, 101, 10))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_ylim(0, 108)
    ax.set_xlabel('Filing Year', fontsize=10, labelpad=6)
    ax.set_ylabel('Usable Extraction Rate (%)', fontsize=10, labelpad=6)
    ax.set_title('Item 1A Extraction: Usable Rate by Year\n'
                 '(N = 8,328 filings, 551 tickers, 2010–2026)',
                 fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8, loc='upper left', framealpha=0.85)
    ax.grid(axis='y', linestyle='--', alpha=0.35, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=200, bbox_inches='tight')
    print(f"\nSaved → {OUT_PATH}")


if __name__ == '__main__':
    main()
