import os
import time
import json
import argparse
from typing import Dict, Any, Iterator, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL_TMPL = "https://data.sec.gov/submissions/CIK{cik_padded}.json"
SEC_ARCHIVES_DOC_URL_TMPL = "https://www.sec.gov/Archives/edgar/data/{cik_nolead}/{acc_nodash}/{primary}"

DEFAULT_TICKERS = ["GOOG", "MSFT", "NVDA"]
DEFAULT_YEARS = ["2022", "2023", "2024"]
DATA_DIR = "data"
CACHE_FILE = os.path.join(DATA_DIR, "sec_tickers_cache.json")
FILINGS_DIR = "filings"


def ensure_dirs() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FILINGS_DIR, exist_ok=True)


def get_user_agent() -> str:
    # Per SEC guidance, include contact email or website in UA
    return os.environ.get(
        "SEC_USER_AGENT",
        "RAG-FinQA/1.0 (contact: youremail@example.com)",
    )


def fetch_ticker_mapping() -> Dict[str, str]:
    # Returns mapping TICKER -> CIK (10-digit zero-padded string)
    headers = {"User-Agent": get_user_agent(), "Accept": "application/json"}
    try:
        resp = requests.get(SEC_TICKERS_URL, headers=headers, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        raise

    mapping: Dict[str, str] = {}
    # The JSON is an object with numeric keys {"0": {"ticker":..., "cik_str":...}, ...}
    for _, entry in payload.items():
        t = str(entry.get("ticker", "")).upper().strip()
        cik_int = int(entry.get("cik_str", 0))
        if t and cik_int:
            mapping[t] = str(cik_int).zfill(10)

    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(mapping, f)
    return mapping


def get_company_submissions(cik_padded: str) -> Dict[str, Any]:
    headers = {"User-Agent": get_user_agent(), "Accept": "application/json"}
    url = SEC_SUBMISSIONS_URL_TMPL.format(cik_padded=cik_padded)
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()


def iter_filing_pages(submissions: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Yield the recent filings, then the older pages SEC keeps in separate files."""
    filings = submissions.get("filings", {})
    yield filings.get("recent", {})
    for page in filings.get("files", []):
        headers = {"User-Agent": get_user_agent(), "Accept": "application/json"}
        time.sleep(0.2)
        resp = requests.get(f"https://data.sec.gov/submissions/{page['name']}", headers=headers, timeout=30)
        resp.raise_for_status()
        yield resp.json()


def find_10k_for_year(submissions: Dict[str, Any], year: str) -> Optional[Dict[str, str]]:
    for page in iter_filing_pages(submissions):
        found = _find_10k_in_page(page, year)
        if found:
            return found
    return None


def _find_10k_in_page(recent: Dict[str, Any], year: str) -> Optional[Dict[str, str]]:
    forms: List[str] = recent.get("form", [])
    filing_dates: List[str] = recent.get("filingDate", [])
    accession_numbers: List[str] = recent.get("accessionNumber", [])
    primary_docs: List[str] = recent.get("primaryDocument", [])
    report_dates: List[str] = recent.get("reportDate", []) if recent.get("reportDate") else []

    for i, form in enumerate(forms):
        if form != "10-K":
            continue
        filing_date = filing_dates[i] if i < len(filing_dates) else ""
        report_date = report_dates[i] if i < len(report_dates) else ""
        # Prefer reportDate if available, else filingDate
        y = (report_date or filing_date)[:4]
        if y == year:
            return {
                "accession": accession_numbers[i],
                "primary": primary_docs[i],
            }
    return None


def download_filing_html(ticker: str, cik_padded: str, acc: str, primary: str) -> str:
    cik_nolead = str(int(cik_padded))
    acc_nodash = acc.replace("-", "")
    url = SEC_ARCHIVES_DOC_URL_TMPL.format(cik_nolead=cik_nolead, acc_nodash=acc_nodash, primary=primary)
    headers = {"User-Agent": get_user_agent(), "Accept": "text/html,application/xhtml+xml"}
    resp = requests.get(url, headers=headers, timeout=60)
    resp.raise_for_status()

    # Choose save name with .html extension
    out_name = f"{ticker}_{acc.split('-')[1]}_10K.html"  # year from accession middle part (YYYY)
    out_path = os.path.join(FILINGS_DIR, out_name)
    with open(out_path, "wb") as f:
        f.write(resp.content)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download 10-K filings (HTML) for given tickers and years from SEC EDGAR")
    parser.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS, help="Tickers to download (e.g., GOOG MSFT NVDA)")
    parser.add_argument("--years", nargs="*", default=DEFAULT_YEARS, help="Years to fetch (e.g., 2022 2023 2024)")
    parser.add_argument("--sleep", type=float, default=0.5, help="Seconds to sleep between SEC requests")
    args = parser.parse_args()

    ensure_dirs()
    mapping = fetch_ticker_mapping()
    sources: Dict[str, str] = {}

    for ticker in args.tickers:
        t = ticker.upper()
        if t not in mapping:
            print(f"Ticker not found in SEC mapping: {t}")
            continue
        cik_padded = mapping[t]
        try:
            submissions = get_company_submissions(cik_padded)
        except Exception as e:
            print(f"Failed to load submissions for {t}: {e}")
            continue

        for year in args.years:
            info = find_10k_for_year(submissions, year)
            if not info:
                print(f"No 10-K found for {t} in {year}")
                continue
            try:
                out = download_filing_html(t, cik_padded, info["accession"], info["primary"]) 
                # Standardize name as TICKER_YEAR_10K.html if possible
                year_str = year
                std_name = f"{t}_{year_str}_10K.html"
                std_path = os.path.join(FILINGS_DIR, std_name)
                if os.path.abspath(out) != os.path.abspath(std_path):
                    try:
                        if os.path.exists(std_path):
                            os.remove(std_path)
                        os.replace(out, std_path)
                        out = std_path
                    except Exception:
                        pass
                sources[os.path.basename(out)] = SEC_ARCHIVES_DOC_URL_TMPL.format(
                    cik_nolead=str(int(cik_padded)),
                    acc_nodash=info["accession"].replace("-", ""),
                    primary=info["primary"],
                )
                print(f"Saved {t} {year} 10-K to {out}")
            except Exception as e:
                print(f"Failed to download {t} {year} 10-K: {e}")
            time.sleep(args.sleep)

    with open(os.path.join(FILINGS_DIR, "sources.json"), "w", encoding="utf-8") as f:
        json.dump(sources, f, indent=2)

    wanted = len(args.tickers) * len(args.years)
    print(f"Downloaded {len(sources)} of {wanted} filings")
    if len(sources) < wanted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
