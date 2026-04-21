"""
extract_item1a_final.py  —  Full pipeline, Jupyter-compatible
All three fixes integrated:
  - get_tenk_body()         isolates 10-K block, strips exhibits/XBRL
  - extract_item1a_final()  three-tier fallback (Item1A / RISK FACTORS / full file)
  - split_sentences()       handles newline-delimited filings
  - extract_cyber_sentences() Florackis-style keyword + window filter

Outputs:
  data/extracted_item1a_final/   — one .txt per filing (cyber sentences only)
  data/item1a_extraction_final_summary.csv
"""

import re
import html
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from tqdm.auto import tqdm

SCAN_CSV    = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/projects/ds_capstone/data/improved_scan_results.csv")
OUT_DIR     = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/projects/ds_capstone/data/extracted_item1a_final")
SUMMARY_OUT = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/projects/ds_capstone/data/item1a_extraction_final_summary.csv")

OUT_DIR.mkdir(exist_ok=True, parents=True)

MIN_SECTION_CHARS = 2_000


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


ITEM_1A_RE = re.compile(
    r"(?:^|\n)\s*ITEM[\s\xa0&;#0-9a-z]{0,10}1[\s\xa0.]*A[\s\xa0.]*"
    r"(?:RISK\s+FACTORS?)?",
    re.I
)
ITEM_1B_RE = re.compile(
    r"(?:^|\n)\s*ITEM[\s\xa0&;#0-9a-z]{0,10}1[\s\xa0.]*B[\s\xa0.]*", re.I
)
ITEM_2_RE = re.compile(
    r"(?:^|\n)\s*ITEM[\s\xa0&;#0-9a-z]{0,10}2[\s\xa0.]*", re.I
)
RISK_FACTORS_RE = re.compile(
    r"(?:^|\n)\s*(RISK\s+FACTORS|Risk\s+Factors)\s*\n"
    r"(?!\s*\d{1,3}\s*\n)"
    r"(?!\s*Page\s+\d)",
    re.I
)
NEXT_SECTION_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"ITEM[\s\xa0]*1[\s.]*B|"
    r"ITEM[\s\xa0]*2[\s.]*|"
    r"UNRESOLVED\s+STAFF\s+COMMENTS|"
    r"PROPERTIES|"
    r"LEGAL\s+PROCEEDINGS"
    r")",
    re.I
)


def find_section_end(text: str, start: int) -> int:
    m1b   = ITEM_1B_RE.search(text, start)
    if m1b:
        return m1b.start()
    m2    = ITEM_2_RE.search(text, start + 100)
    if m2:
        return m2.start()
    mnext = NEXT_SECTION_RE.search(text, start + 100)
    if mnext:
        return mnext.start()
    return len(text)


def extract_item1a_final(raw: str):
    """
    Returns (section_text, flag).
    Flags: ok | ok_tenk_block | fallback_rf | toc_only | no_match
    """
    tenk_body = get_tenk_body(raw)
    clean     = html_to_text(tenk_body)

    # Tier 1 — Item 1A regex on 10-K block
    candidates = []
    for m1 in ITEM_1A_RE.finditer(clean):
        end     = find_section_end(clean, m1.end())
        snippet = clean[m1.start():end].strip()
        candidates.append(snippet)

    if candidates:
        best = max(candidates, key=len)
        if len(best) >= MIN_SECTION_CHARS:
            flag = "ok_tenk_block" if tenk_body != raw else "ok"
            return best, flag

    # Tier 2 — RISK FACTORS heading fallback (MCD-style)
    rf_candidates = []
    for m_rf in RISK_FACTORS_RE.finditer(clean):
        end     = find_section_end(clean, m_rf.end())
        snippet = clean[m_rf.start():end].strip()
        rf_candidates.append(snippet)

    if rf_candidates:
        best_rf = max(rf_candidates, key=len)
        if len(best_rf) >= MIN_SECTION_CHARS:
            return best_rf, "fallback_rf"

    # Tier 3 — full file fallback (catches 3MB truncation cases)
    if tenk_body != raw:
        clean_full     = html_to_text(raw)
        full_candidates = []
        for m1 in ITEM_1A_RE.finditer(clean_full):
            end     = find_section_end(clean_full, m1.end())
            snippet = clean_full[m1.start():end].strip()
            full_candidates.append(snippet)

        if full_candidates:
            best_full = max(full_candidates, key=len)
            if len(best_full) >= MIN_SECTION_CHARS:
                return best_full, "ok"

    all_candidates = candidates + rf_candidates
    if all_candidates:
        return max(all_candidates, key=len), "toc_only"

    return None, "no_match"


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
    keep      = set()
    for i, sent in enumerate(sentences):
        if DIRECT_CYBER.search(sent):
            keep.add(i)
            for j in range(i + 1, min(i + 1 + window, len(sentences))):
                keep.add(j)
    if not keep:
        return ""
    return " ".join(sentences[i] for i in sorted(keep))


def main():
    df = pd.read_csv(SCAN_CSV)
    print(f"Loaded {len(df)} filings — starting extraction\n")

    records = []

    for row in tqdm(df.itertuples(), total=len(df), desc="Extracting"):
        rec = {
            "ticker":           row.ticker,
            "accession":        row.accession,
            "extraction_flag":  "error",
            "section_chars":    0,
            "cyber_chars":      0,
            "cyber_sentences":  0,
            "extracted":        False,
            "out_path":         row.path,
        }

        try:
            raw     = Path(row.path).read_text(errors="ignore")
            section, flag = extract_item1a_final(raw)
            rec["extraction_flag"] = flag

            if section:
                section = html.unescape(section)
                rec["section_chars"] = len(section)

                cyber = extract_cyber_sentences(section)
                rec["cyber_chars"]    = len(cyber)
                rec["cyber_sentences"] = len(split_sentences(cyber)) if cyber else 0

                if flag not in ("toc_only", "no_match") and cyber:
                    out_file = OUT_DIR / f"{row.ticker}_{row.accession}_Item1A.txt"
                    out_file.write_text(cyber, encoding="utf-8")
                    rec["extracted"] = True
                    rec["out_path"]  = str(out_file)

                elif flag not in ("toc_only", "no_match") and not cyber:
                    # empty marker tells downstream this filing was attempted, not skipped
                    out_file = OUT_DIR / f"{row.ticker}_{row.accession}_Item1A_NOCYBER.txt"
                    out_file.write_text("", encoding="utf-8")
                    rec["out_path"] = str(out_file)

        except Exception as e:
            rec["extraction_flag"] = f"error: {e}"
            print(f"  ERROR {row.path}: {e}")

        records.append(rec)

    df_out = pd.DataFrame(records)
    df_out.to_csv(SUMMARY_OUT, index=False)

    total     = len(df_out)
    ok        = df_out["extraction_flag"].isin(["ok","ok_tenk_block"]).sum()
    fallback  = (df_out["extraction_flag"] == "fallback_rf").sum()
    toc_only  = (df_out["extraction_flag"] == "toc_only").sum()
    no_match  = (df_out["extraction_flag"] == "no_match").sum()
    errors    = df_out["extraction_flag"].str.startswith("error").sum()
    extracted = df_out["extracted"].sum()
    has_cyber = (df_out["cyber_chars"] > 0).sum()

    print(f"\n{'='*60}")
    print(f"EXTRACTION COMPLETE")
    print(f"{'='*60}")
    print(f"Total filings        : {total:,}")
    print(f"Flag = ok            : {ok:,}  ({ok/total*100:.1f}%)")
    print(f"Flag = fallback_rf   : {fallback:,}  ({fallback/total*100:.1f}%)")
    print(f"Flag = toc_only      : {toc_only:,}  ({toc_only/total*100:.1f}%)")
    print(f"Flag = no_match      : {no_match:,}  ({no_match/total*100:.1f}%)")
    print(f"Flag = error         : {errors:,}")
    print(f"Files written        : {extracted:,}  ({extracted/total*100:.1f}%)")
    print(f"With cyber content   : {has_cyber:,}  ({has_cyber/total*100:.1f}%)")
    print(f"Median section chars : {df_out['section_chars'].median():,.0f}")
    print(f"Median cyber chars   : {df_out['cyber_chars'].median():,.0f}")
    print(f"\nSummary CSV          : {SUMMARY_OUT}")
    print(f"Output directory     : {OUT_DIR}")
    print(f"{'='*60}")

    review = df_out[
        df_out["extraction_flag"].isin(["toc_only","no_match"]) |
        df_out["extraction_flag"].str.startswith("error")
    ]
    if len(review) > 0:
        review_path = SUMMARY_OUT.parent / "extraction_needs_review.csv"
        review.to_csv(review_path, index=False)
        print(f"\n{len(review)} filings need review → {review_path}")


main()
