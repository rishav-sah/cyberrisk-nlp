"""
Download 8-K filings for all corpus tickers (2022-01-01 → today) and parse
for Item 1.05 (mandatory cybersecurity disclosure, effective Dec 18 2023).

Date window rationale:
  2022-01-01 – 2023-12-17 : voluntary baseline (pre-rule)
  2023-12-18 – present    : mandatory Item 1.05 (post-rule / treatment)

For each downloaded filing the script extracts:
  ticker, accession, filed_date, period_of_report,
  has_item105, item105_text (first 1,000 chars), n_cyber_keywords

Outputs
-------
  data/raw/sec_8k/sec-edgar-filings/<TICKER>/8-K/...  (raw filings)
  data/outputs/sec_8k_summary.csv                     (parsed metadata)

Resume-safe: tickers already present in the download folder are skipped
unless --force is passed.

Usage
-----
  python src/data/fetch_8k_items.py            # full run
  python src/data/fetch_8k_items.py --force    # re-download everything
  python src/data/fetch_8k_items.py --parse-only  # skip download, re-parse
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
import pandas as pd
from sec_edgar_downloader import Downloader

ROOT        = Path(__file__).resolve().parents[2]
RAW_DIR     = ROOT / "data/raw/sec_8k"
PANEL_PATH  = ROOT / "data/outputs/panel_merged.csv"
OUT_CSV     = ROOT / "data/outputs/sec_8k_summary.csv"
CIK_CACHE   = RAW_DIR / "cik_mapping_cache.json"   # avoids repeated SEC hits

COMPANY     = "RishavResearch"
EMAIL       = "rsah.pro@gmail.com"
AFTER_DATE  = "2022-01-01"
BEFORE_DATE = datetime.today().strftime("%Y-%m-%d")
SEC_HEADERS = {"User-Agent": f"{COMPANY} {EMAIL}"}

RULE_DATE = datetime(2023, 12, 18)

# Cyber keywords for fallback flagging (pre-rule voluntary disclosures)
CYBER_KW = re.compile(
    r"\b(cybersecurity|cyber\s*incident|cyber\s*attack|data\s*breach|"
    r"ransomware|unauthorized\s*access|security\s*incident|"
    r"information\s*security)\b",
    re.IGNORECASE,
)

# Item 1.05 pattern — various formatting styles seen in SEC filings
ITEM105_PAT = re.compile(
    r"item\s*1[\.\-\s]05\b[^\n]{0,120}",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Parse a single full-submission.txt
# ---------------------------------------------------------------------------

def parse_submission(path: Path, ticker: str) -> Optional[Dict]:
    """Extract metadata and Item 1.05 content from one 8-K submission."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None

    # Header fields
    filed_date        = _header_field(text, "FILED AS OF DATE")
    period_of_report  = _header_field(text, "CONFORMED PERIOD OF REPORT")
    accession         = path.parent.name  # directory name is accession number

    # Normalise date strings
    filed_dt = _parse_dt(filed_date)

    # Item 1.05 detection
    m105 = ITEM105_PAT.search(text)
    has_item105  = m105 is not None
    item105_text = ""
    if has_item105:
        start = m105.start()
        # Grab up to 1,000 chars after the match start
        item105_text = text[start : start + 1_000].replace("\n", " ").strip()

    n_cyber = len(CYBER_KW.findall(text))

    return {
        "ticker":           ticker,
        "accession":        accession,
        "filed_date":       filed_date,
        "period_of_report": period_of_report,
        "post_rule":        int(filed_dt >= RULE_DATE) if filed_dt else None,
        "has_item105":      int(has_item105),
        "n_cyber_kw":       n_cyber,
        "item105_text":     item105_text,
    }


def _header_field(text: str, field: str) -> str:
    m = re.search(rf"{re.escape(field)}:\s*(\S+)", text, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _parse_dt(s: str) -> Optional[datetime]:
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except (ValueError, TypeError):
            pass
    return None


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def fetch_cik_mapping(retries: int = 6) -> dict:
    """
    Fetch SEC ticker→CIK mapping with local cache (24-hour TTL).
    Avoids hitting the SEC endpoint on every Downloader init.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Use cache if it exists and is < 24 hours old
    if CIK_CACHE.exists():
        age = datetime.now() - datetime.fromtimestamp(CIK_CACHE.stat().st_mtime)
        if age < timedelta(hours=24):
            with open(CIK_CACHE) as f:
                return json.load(f)
            print("  CIK mapping loaded from cache")

    url = "https://www.sec.gov/files/company_tickers_exchange.json"
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            with open(CIK_CACHE, "w") as f:
                json.dump(data, f)
            print(f"  CIK mapping fetched from SEC and cached → {CIK_CACHE.name}")
            return data
        except Exception as e:
            if attempt < retries - 1:
                wait = 30 * (2 ** attempt)   # 30s, 60s, 120s, 240s, 480s
                print(f"  CIK mapping fetch failed (attempt {attempt+1}/{retries}): "
                      f"{e}. Sleeping {wait}s...")
                time.sleep(wait)
            else:
                raise RuntimeError(f"Could not fetch CIK mapping after {retries} attempts: {e}")


def make_downloader() -> Downloader:
    """
    Instantiate Downloader and inject the cached CIK mapping so that
    the library does not hit the SEC endpoint again on init.
    """
    mapping_data = fetch_cik_mapping()

    # Build the ticker→CIK dict that sec_edgar_downloader expects:
    # {ticker_upper: str(cik_zero_padded_10)}
    cik_map = {}
    fields = mapping_data.get("fields", [])
    data   = mapping_data.get("data", {})
    try:
        t_idx   = fields.index("ticker")
        cik_idx = fields.index("cik")
        rows    = data.values() if isinstance(data, dict) else data
        for row in rows:
            ticker = str(row[t_idx]).upper()
            cik    = str(row[cik_idx]).zfill(10)
            cik_map[ticker] = cik
    except (ValueError, KeyError, TypeError):
        # Fallback: let the library fetch normally if structure changes
        print("  WARNING: unexpected CIK mapping structure — falling back to live fetch")
        return Downloader(COMPANY, EMAIL, RAW_DIR)

    dl = Downloader.__new__(Downloader)
    dl.company_name         = COMPANY
    dl.email_address        = EMAIL
    dl.download_folder      = RAW_DIR
    dl.user_agent           = f"{COMPANY} {EMAIL}"
    dl.ticker_to_cik_mapping = cik_map
    print(f"  Downloader ready ({len(cik_map):,} tickers in CIK map)")
    return dl


def download_tickers(tickers: List[str], force: bool,
                     dl: Downloader) -> Tuple[int, int]:
    filing_base = RAW_DIR / "sec-edgar-filings"

    skipped = downloaded = failed = 0
    n = len(tickers)

    for i, ticker in enumerate(tickers, 1):
        ticker_dir = filing_base / ticker / "8-K"
        if not force and ticker_dir.exists() and any(ticker_dir.iterdir()):
            skipped += 1
            if i % 50 == 0:
                print(f"  [{i}/{n}] skipping already-downloaded tickers...")
            continue

        # exponential backoff on 429; library doesn't raise so we catch it ourselves
        for attempt in range(3):
            try:
                dl.get("8-K", ticker, after=AFTER_DATE, before=BEFORE_DATE)
                downloaded += 1
                break
            except Exception as e:
                err = str(e)
                if "429" in err and attempt < 2:
                    wait = 10 * (2 ** attempt)   # 10s, 20s
                    print(f"  [{i}/{n}] {ticker}: 429 rate-limited, "
                          f"sleeping {wait}s then retry {attempt+2}/3")
                    time.sleep(wait)
                else:
                    print(f"  [{i}/{n}] {ticker}: FAILED — {e}")
                    failed += 1
                    break

        if i % 25 == 0:
            print(f"  [{i}/{n}] {downloaded} fetched | "
                  f"{skipped} skipped | {failed} failed")

        time.sleep(1.5)  # each ticker = index fetch + N downloads; ~0.67/s stays inside SEC limits

    return downloaded, skipped


# ---------------------------------------------------------------------------
# Parse all downloaded filings
# ---------------------------------------------------------------------------

def parse_all(tickers: List[str]) -> pd.DataFrame:
    filing_base = RAW_DIR / "sec-edgar-filings"
    records     = []
    missing     = 0

    for ticker in tickers:
        ticker_dir = filing_base / ticker / "8-K"
        if not ticker_dir.exists():
            missing += 1
            continue
        for acc_dir in sorted(ticker_dir.iterdir()):
            sub = acc_dir / "full-submission.txt"
            if not sub.exists():
                continue
            rec = parse_submission(sub, ticker)
            if rec:
                records.append(rec)

    df = pd.DataFrame(records)
    if df.empty:
        print("WARNING: No filings parsed — download may have failed.")
        return df

    df = df.sort_values(["ticker", "filed_date"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame):
    if df.empty:
        return
    print(f"\n{'='*55}")
    print("8-K FETCH & PARSE SUMMARY")
    print(f"{'='*55}")
    print(f"Total filings parsed        : {len(df):,}")
    print(f"Unique tickers              : {df['ticker'].nunique():,}")
    print(f"Filings with Item 1.05      : {df['has_item105'].sum():,}")
    print(f"Filings with ≥1 cyber kw    : {(df['n_cyber_kw'] > 0).sum():,}")

    post = df[df["post_rule"] == 1]
    pre  = df[df["post_rule"] == 0]
    print(f"\nPre-rule  (before Dec 18 2023): {len(pre):,} filings  "
          f"| Item 1.05: {pre['has_item105'].sum():,}")
    print(f"Post-rule (Dec 18 2023+)      : {len(post):,} filings  "
          f"| Item 1.05: {post['has_item105'].sum():,}")

    if post["has_item105"].sum() > 0:
        top = (df[df["has_item105"] == 1]
               .groupby("ticker")
               .agg(n_105=("has_item105", "sum"),
                    first_105=("filed_date", "min"))
               .sort_values("n_105", ascending=False)
               .head(20))
        print(f"\nTop 20 tickers by Item 1.05 filing count:")
        print(top.to_string())

    print(f"\nItem 1.05 filings by filed month (post-rule):")
    if not post.empty and post["has_item105"].sum() > 0:
        post105 = post[post["has_item105"] == 1].copy()
        post105["month"] = post105["filed_date"].str[:7]
        print(post105.groupby("month").size().to_string())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force",      action="store_true",
                    help="Re-download even if already present")
    ap.add_argument("--parse-only", action="store_true",
                    help="Skip download, only re-parse existing filings")
    args = ap.parse_args()

    panel   = pd.read_csv(PANEL_PATH)
    tickers = sorted(panel["ticker"].str.upper().str.strip().unique().tolist())
    print(f"Corpus tickers : {len(tickers)}")
    print(f"Date window    : {AFTER_DATE} → {BEFORE_DATE}")
    print(f"Rule cutoff    : {RULE_DATE.date()} (Item 1.05 mandatory)")
    print(f"Download dir   : {RAW_DIR}")

    if not args.parse_only:
        print(f"\nDownloading 8-K filings ({AFTER_DATE} → {BEFORE_DATE})...")
        print("Initialising SEC EDGAR downloader (fetches CIK mapping)...")
        dl = make_downloader()
        downloaded, skipped = download_tickers(tickers, force=args.force, dl=dl)
        print(f"\nDownload complete: {downloaded} fetched, {skipped} skipped (already present)")
    else:
        print("\n--parse-only: skipping download step")

    print("\nParsing downloaded filings for Item 1.05 content...")
    df = parse_all(tickers)

    if df.empty:
        print("No records to save. Exiting.")
        sys.exit(1)

    df.to_csv(OUT_CSV, index=False)
    print(f"Saved → {OUT_CSV}")

    print_summary(df)


if __name__ == "__main__":
    main()
