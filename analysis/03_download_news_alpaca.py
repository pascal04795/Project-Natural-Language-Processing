"""Download news headlines for the Nasdaq-100 from the Alpaca News API (Benzinga).

Run:  .venv/Scripts/python analysis/03_download_news_alpaca.py [--test]
Needs a free Alpaca account. Put the keys into a file .env in the project root
(never commit it; .env is in .gitignore):

    ALPACA_API_KEY=...
    ALPACA_API_SECRET=...

--test fetches one page for AAPL only and prints how far back the history goes.
Without it, the script downloads month by month into
data/raw/alpaca_news/YYYY-MM.parquet and skips months that already exist, so it
can be stopped and restarted.
"""
from datetime import date
import os
import sys
import time

from dotenv import load_dotenv
import pandas as pd
import requests

from common import END, RAW, ROOT, START, load_universe

URL = "https://data.alpaca.markets/v1beta1/news"
OUT = RAW / "alpaca_news"
PAGE_SIZE = 50  # maximum the API allows
MAX_CALLS_PER_MIN = 180  # the free plan allows 200


def session() -> requests.Session:
    load_dotenv(ROOT / ".env")
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_API_SECRET")
    if not key or not secret:
        sys.exit("ALPACA_API_KEY / ALPACA_API_SECRET missing in .env")
    s = requests.Session()
    s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
    return s


def get(s: requests.Session, params: dict) -> dict:
    for attempt in range(8):
        r = s.get(URL, params=params, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(60, 2 ** attempt))
            continue
        r.raise_for_status()
        time.sleep(60 / MAX_CALLS_PER_MIN)
        return r.json()
    r.raise_for_status()
    return {}


def fetch(s: requests.Session, symbols: list[str], start: str, end: str) -> pd.DataFrame:
    params = {"symbols": ",".join(symbols), "start": start, "end": end,
              "limit": PAGE_SIZE, "sort": "asc", "include_content": "false"}
    rows, token = [], None
    while True:
        if token:
            params["page_token"] = token
        data = get(s, params)
        for n in data.get("news", []):
            rows.append({"id": n["id"], "created_at": n["created_at"], "updated_at": n["updated_at"],
                         "headline": n["headline"], "summary": n.get("summary", ""),
                         "author": n.get("author", ""), "source": n.get("source", ""),
                         "url": n.get("url", ""), "symbols": n.get("symbols", [])})
        token = data.get("next_page_token")
        if not token:
            break
    df = pd.DataFrame(rows)
    if not df.empty:
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
        df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
    return df


def test(s: requests.Session) -> None:
    for start in ["2023-11-01", "2024-06-01", "2025-06-01"]:
        end = (pd.Timestamp(start) + pd.Timedelta(days=7)).date().isoformat()
        d = get(s, {"symbols": "AAPL", "start": start, "end": end, "limit": PAGE_SIZE, "sort": "asc"})
        news = d.get("news", [])
        first = news[0]["created_at"] if news else "-"
        print(f"AAPL {start}..{end}: {len(news)} articles on the first page, first at {first}")
        if news:
            print("  e.g.", news[0]["headline"][:100])


def main() -> None:
    s = session()
    if "--test" in sys.argv:
        test(s)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    symbols = load_universe()
    last_day = min(pd.Timestamp(END), pd.Timestamp(date.today()))
    for month in pd.period_range(START, last_day, freq="M"):
        path = OUT / f"{month}.parquet"
        if path.exists():
            continue
        start = month.start_time.date().isoformat()
        end = min(month.end_time.normalize(), last_day).date().isoformat() + "T23:59:59Z"
        t0 = time.time()
        df = fetch(s, symbols, start + "T00:00:00Z", end)
        # Write the current, unfinished month under a temporary name so a rerun fetches it again.
        target = path if month.end_time < last_day else OUT / f"{month}.partial.parquet"
        df.to_parquet(target)
        print(f"{month}: {len(df):6,} articles  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
