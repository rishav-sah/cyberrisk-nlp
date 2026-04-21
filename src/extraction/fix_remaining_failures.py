"""
fix_remaining_failures.py  —  Jupyter-compatible
Fixes two remaining failure patterns:

  Pattern A — SWBI/ALK: inline TOC where page number follows section header
              on same line. RISK FACTORS heading exists but regex misses it
              because content starts on same line with no newline separator.

  Pattern B — ALNT: HTML anchor tags <a name="item1a"> stripped by BS4,
              leaving no plain-text marker. Fix: search raw HTML for anchors
              before stripping, then extract surrounding content.

After confirming fixes work, these cases can be patched in the summary CSV
without re-running the full pipeline (only 219 filings affected).
"""

import re
import html
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup

REVIEW_CSV  = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/projects/ds_capstone/data/extraction_needs_review.csv")
SCAN_CSV    = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/projects/ds_capstone/data/improved_scan_results.csv")
SUMMARY_CSV = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/projects/ds_capstone/data/item1a_extraction_final_summary.csv")
OUT_DIR     = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/projects/ds_capstone/data/extracted_item1a_final")

MIN_SECTION_CHARS = 2_000

df_review = pd.read_csv(REVIEW_CSV)
df_scan   = pd.read_csv(SCAN_CSV)
df_summary = pd.read_csv(SUMMARY_CSV)


def get_tenk_body(raw: str) -> str:
    m = re.search(
        r'<DOCUMENT>\s*<TYPE>10-K.*?<TEXT>(.*?)</TEXT>',
        raw, re.I | re.DOTALL
    )
    return m.group(1) if m else raw

def html_to_text(raw: str) -> str:
    for parser in ("lxml", "html.parser"):
        try:
            soup = BeautifulSoup(raw, parser)
            break
        except Exception:
            continue
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text("\n", strip=True)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text

def split_sentences(text: str) -> list:
    text  = re.sub(r"\n{3,}", "\n\n", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]

DIRECT_CYBER = re.compile(
    r"\b(cyberattack|cybersecurity|cyber[\s\-]?risk|cyber[\s\-]?incident|"
    r"hacker|hacking|malware|phishing|ransomware|unauthorized[\s\-]access|"
    r"data[\s\-]breach|security[\s\-]breach|denial[\s\-]of[\s\-]service|"
    r"intrusion|social[\s\-]engineering|computer[\s\-]virus|"
    r"cyber[\s\-]intrusion)\b",
    re.I
)

def extract_cyber_sentences(section_text: str, window: int = 10) -> str:
    sentences = split_sentences(section_text)
    keep = set()
    for i, sent in enumerate(sentences):
        if DIRECT_CYBER.search(sent):
            keep.add(i)
            for j in range(i + 1, min(i + 1 + window, len(sentences))):
                keep.add(j)
    if not keep:
        return ""
    return " ".join(sentences[i] for i in sorted(keep))


# Fix A: relaxed RISK FACTORS regex for SWBI/ALK-style filings.
# Original pattern required a newline after "Risk Factors"; these filings
# start content on the same line as the heading with no separator.
RISK_FACTORS_RELAXED = re.compile(
    r"(?:^|\n)\s*(?:ITEM[\s\xa0]*1[\s.]*A[\s\xa0.]*)?RISK\s+FACTORS"
    r"(?:\s+AND\s+[A-Z][^\n]{0,80})?"
    r"(?:\n|(?=\s+[A-Z][a-z]))",
    re.I
)

NEXT_SECTION_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"ITEM[\s\xa0]*1[\s.]*[BC]|"
    r"ITEM[\s\xa0]*2[\s.]*|"
    r"UNRESOLVED\s+STAFF|"
    r"PROPERTIES\b|"
    r"LEGAL\s+PROCEEDINGS"
    r")",
    re.I
)

def extract_via_risk_factors_relaxed(clean: str) -> str | None:
    """Find Risk Factors section using relaxed heading match."""
    candidates = []
    for m in RISK_FACTORS_RELAXED.finditer(clean):
        after = clean[m.end():m.end()+30].strip()
        if re.match(r'^\d{1,3}\s*$', after):
            continue
        if re.match(r'^page\s+\d', after, re.I):
            continue

        end_m = NEXT_SECTION_RE.search(clean, m.end() + 50)
        end   = end_m.start() if end_m else len(clean)
        snippet = clean[m.start():end].strip()
        candidates.append(snippet)

    if not candidates:
        return None
    best = max(candidates, key=len)
    return best if len(best) >= MIN_SECTION_CHARS else None


# Fix B: anchor-based extraction for ALNT-style filings where BS4 strips
# <a name="item1a"> leaving no plain-text marker.
ANCHOR_1A_RE = re.compile(
    r'<a[^>]+(?:name|id)\s*=\s*["\']?'
    r'(?:item1a|item_1a|risk[_\-]?factors?|s000001|toc_item1a)["\']?[^>]*>',
    re.I
)

def extract_via_anchor(raw_html: str) -> str | None:
    """
    Find <a name="item1a"> anchor in raw HTML,
    then extract text from that point to the next major section anchor.
    """
    m = ANCHOR_1A_RE.search(raw_html)
    if not m:
        return None

    chunk = raw_html[m.start() : m.start() + 500_000]

    next_anchor = re.search(
        r'<a[^>]+(?:name|id)\s*=\s*["\']?'
        r'(?:item1b|item_1b|item2|item_2|unresolved)["\']?',
        chunk[100:], re.I
    )
    if next_anchor:
        chunk = chunk[:next_anchor.start() + 100]

    clean = html_to_text(chunk)
    clean = re.sub(r"\n{3,}", "\n\n", clean)

    return clean if len(clean) >= MIN_SECTION_CHARS else None


print(f"Processing {len(df_review)} review filings...\n")

rescued   = []
still_bad = []

for _, row in df_review.iterrows():
    ticker    = row["ticker"]
    accession = row["accession"]
    flag      = row["extraction_flag"]

    scan_rows = df_scan[df_scan["ticker"] == ticker]
    if scan_rows.empty:
        still_bad.append({**row, "fix_flag": "ticker_not_in_scan"})
        continue

    # match on accession if possible, else take first
    acc_rows = scan_rows[scan_rows["accession"] == accession]
    file_path = Path(acc_rows.iloc[0]["path"] if not acc_rows.empty
                     else scan_rows.iloc[0]["path"])

    try:
        raw   = file_path.read_text(errors="ignore")
        body  = get_tenk_body(raw)
        clean = html_to_text(body)

        section  = None
        fix_used = None

        section = extract_via_risk_factors_relaxed(clean)
        if section:
            fix_used = "fix_a_relaxed_rf"

        if not section:
            section = extract_via_anchor(raw)
            if section:
                fix_used = "fix_b_anchor"

        if section:
            section = html.unescape(section)
            cyber   = extract_cyber_sentences(section)
            n_sents = len(split_sentences(cyber)) if cyber else 0

            if cyber:
                out_file = OUT_DIR / f"{ticker}_{accession}_Item1A.txt"
                out_file.write_text(cyber, encoding="utf-8")
                rescued.append({
                    "ticker": ticker, "accession": accession,
                    "fix_used": fix_used,
                    "section_chars": len(section),
                    "cyber_chars": len(cyber),
                    "cyber_sentences": n_sents,
                    "first_cyber": split_sentences(cyber)[0][:80] if cyber else ""
                })
            else:
                rescued.append({
                    "ticker": ticker, "accession": accession,
                    "fix_used": fix_used + "_no_cyber",
                    "section_chars": len(section),
                    "cyber_chars": 0, "cyber_sentences": 0, "first_cyber": ""
                })
        else:
            still_bad.append({
                "ticker": ticker, "accession": accession,
                "original_flag": flag, "fix_flag": "unfixable"
            })

    except Exception as e:
        still_bad.append({
            "ticker": ticker, "accession": accession,
            "original_flag": flag, "fix_flag": f"error: {e}"
        })

df_rescued   = pd.DataFrame(rescued)
df_still_bad = pd.DataFrame(still_bad)

print("=" * 60)
print("FIX RESULTS")
print("=" * 60)
print(f"Total review filings : {len(df_review)}")
print(f"Rescued              : {len(df_rescued)}")
print(f"Still failing        : {len(df_still_bad)}")

if len(df_rescued) > 0:
    print(f"\nRescued by fix used:")
    print(df_rescued["fix_used"].value_counts().to_string())
    print(f"\nRescued with cyber content  : {(df_rescued['cyber_chars']>0).sum()}")
    print(f"Rescued without cyber       : {(df_rescued['cyber_chars']==0).sum()}")
    print(f"\nSample rescued filings:")
    cols = ["ticker","accession","fix_used","section_chars","cyber_chars","cyber_sentences"]
    print(df_rescued[cols].head(10).to_string(index=False))

if len(df_still_bad) > 0:
    print(f"\nStill failing ({len(df_still_bad)}):")
    print(df_still_bad[["ticker","accession","fix_flag"]].head(10).to_string(index=False))
    bad_path = SUMMARY_CSV.parent / "extraction_still_failing.csv"
    df_still_bad.to_csv(bad_path, index=False)
    print(f"Saved to: {bad_path}")

if len(df_rescued) > 0:
    rescued_path = SUMMARY_CSV.parent / "extraction_rescued.csv"
    df_rescued.to_csv(rescued_path, index=False)
    print(f"\nRescued CSV: {rescued_path}")
