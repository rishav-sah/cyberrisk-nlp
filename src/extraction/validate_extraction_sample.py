"""
validate_extraction_sample.py  —  Jupyter-compatible version
Run all cells top to bottom. Change N_SAMPLE if you want more filings.
"""

import re
import html
import random
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

N_SAMPLE  = 15
SEED      = 42

SCAN_CSV  = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/projects/ds_capstone/data/improved_scan_results.csv")
VAL_OUT   = Path("/a/bear.cs.fiu.edu./disk/bear-b/users/rsah003/projects/ds_capstone/data/validation_sample.csv")

MIN_SECTION_CHARS = 2_000


def html_to_text(raw: str) -> str:
    for parser in ("lxml", "html.parser", "html5lib"):
        try:
            soup = BeautifulSoup(raw, parser)
            break
        except Exception:
            continue
    else:
        return raw
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text("\n", strip=True)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


ITEM_1A_RE = re.compile(
    r"(?:^|\n)\s*ITEM[\s\xa0&;#0-9a-z]{0,10}1[\s\xa0.]*A[\s\xa0.]*(?:RISK\s+FACTORS?)?",
    re.I
)
ITEM_1B_RE = re.compile(
    r"(?:^|\n)\s*ITEM[\s\xa0&;#0-9a-z]{0,10}1[\s\xa0.]*B[\s\xa0.]*", re.I
)
ITEM_2_RE = re.compile(
    r"(?:^|\n)\s*ITEM[\s\xa0&;#0-9a-z]{0,10}2[\s\xa0.]*", re.I
)
DIRECT_CYBER = re.compile(
    r"\b(cyberattack|cybersecurity|cyber[\s\-]?risk|cyber[\s\-]?incident|"
    r"hacker|hacking|malware|phishing|ransomware|unauthorized[\s\-]access|"
    r"data[\s\-]breach|security[\s\-]breach|denial[\s\-]of[\s\-]service|"
    r"intrusion|social[\s\-]engineering|computer[\s\-]virus|"
    r"cyber[\s\-]intrusion)\b",
    re.I
)


def extract_item1a(text: str):
    candidates = []
    for m1 in ITEM_1A_RE.finditer(text):
        start = m1.start()
        m2 = ITEM_1B_RE.search(text, m1.end())
        if m2:
            end = m2.start()
        else:
            m2b = ITEM_2_RE.search(text, m1.end() + 100)
            end = m2b.start() if m2b else len(text)
        candidates.append(text[start:end].strip())

    if not candidates:
        return None, "no_match"
    best = max(candidates, key=len)
    flag = "ok" if len(best) >= MIN_SECTION_CHARS else "toc_only"
    return best, flag


def extract_cyber_sentences(section_text: str, window: int = 10) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", section_text)
    keep = set()
    for i, sent in enumerate(sentences):
        if DIRECT_CYBER.search(sent):
            keep.add(i)
            for j in range(i + 1, min(i + 1 + window, len(sentences))):
                keep.add(j)
    if not keep:
        return ""
    return " ".join(sentences[i] for i in sorted(keep))


df = pd.read_csv(SCAN_CSV)
sample = df.sample(n=min(N_SAMPLE, len(df)), random_state=SEED)
print(f"Loaded {len(df)} filings — validating {len(sample)} samples\n")

records = []

for i, row in enumerate(sample.itertuples(), 1):
    rec = {
        "ticker":           row.ticker,
        "accession":        row.accession,
        "scan_has_item1a":  row.has_item1a,
        "extraction_flag":  "error",
        "n_item1a_matches": 0,
        "section_chars":    0,
        "cyber_chars":      0,
        "cyber_sentences":  0,
        "first_100_chars":  "",
        "first_cyber_sent": "",
        "verdict":          "FAIL",
    }

    try:
        raw   = Path(row.path).read_text(errors="ignore")
        clean = html_to_text(raw)

        rec["n_item1a_matches"] = len(ITEM_1A_RE.findall(clean))

        section, flag = extract_item1a(clean)
        rec["extraction_flag"] = flag

        if section:
            section = html.unescape(section)
            rec["section_chars"]   = len(section)
            rec["first_100_chars"] = section[:100].replace("\n", " ").strip()

            cyber = extract_cyber_sentences(section)
            rec["cyber_chars"]     = len(cyber)
            rec["cyber_sentences"] = len(re.split(r"(?<=[.!?])\s+", cyber)) if cyber else 0

            if cyber:
                rec["first_cyber_sent"] = re.split(r"(?<=[.!?])\s+", cyber)[0][:120]

            if flag == "ok" and cyber:
                rec["verdict"] = "OK"
            elif flag == "ok" and not cyber:
                rec["verdict"] = "OK section - NO cyber content"
            elif flag == "toc_only":
                rec["verdict"] = "TOC only - section too short"

    except Exception as e:
        rec["extraction_flag"] = f"error: {e}"

    records.append(rec)

    print(f"[{i:02d}] {rec['ticker']:<12}  {rec['accession']}")
    print(f"      scan has_item1a : {rec['scan_has_item1a']}")
    print(f"      regex matches   : {rec['n_item1a_matches']}  (2 = TOC + section, normal)")
    print(f"      extraction flag : {rec['extraction_flag']}")
    print(f"      section chars   : {rec['section_chars']:,}")
    print(f"      cyber chars     : {rec['cyber_chars']:,}  ({rec['cyber_sentences']} sentences)")
    print(f"      first 100 chars : {rec['first_100_chars']}")
    print(f"      first cyber sent: {rec['first_cyber_sent']}")
    print(f"      verdict         : {rec['verdict']}")
    print()

df_rec = pd.DataFrame(records)

print("=" * 60)
print("AGGREGATE SUMMARY")
print("=" * 60)
print(df_rec["verdict"].value_counts().to_string())
print(f"\nMedian section chars : {df_rec['section_chars'].median():,.0f}")
print(f"Median cyber chars   : {df_rec['cyber_chars'].median():,.0f}")
print(f"Zero cyber content   : {(df_rec['cyber_chars'] == 0).sum()} / {len(df_rec)}")
print(f"\nSaved to: {VAL_OUT}")

df_rec.to_csv(VAL_OUT, index=False)

# renders nicely in Jupyter
df_rec[["ticker", "accession", "section_chars", "cyber_chars", "cyber_sentences", "verdict"]]
