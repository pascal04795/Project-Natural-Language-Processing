"""Save the current Nasdaq-100 constituents to analysis/nasdaq100.csv.

Run:  .venv/Scripts/python analysis/01_universe.py
Source: the table on the English Wikipedia page "List of NASDAQ-100 companies".
Company names are kept for the relevance filter (does a headline name the firm?).
The list is today's, so stocks that left the index during the backtest period
are missing (survivorship bias); the paper has to say so.
"""
from datetime import date
from io import StringIO

import pandas as pd
import requests

from common import UNIVERSE_FILE

URL = "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"


def main() -> None:
    html = requests.get(URL, headers={"User-Agent": "dhbw-nlp-student-project/1.0"}, timeout=30).text
    tables = pd.read_html(StringIO(html))
    table = next(t for t in tables if "Ticker" in t.columns and len(t) >= 90)
    # Yahoo writes share classes with a dash (BRK-B); Wikipedia uses a dot.
    out = table[["Ticker", "Company"]].rename(columns=str.lower)
    out["ticker"] = out["ticker"].astype(str).str.strip().str.replace(".", "-", regex=False)
    out = out.sort_values("ticker")
    with open(UNIVERSE_FILE, "w", encoding="utf-8", newline="") as f:
        f.write(f"# Nasdaq-100 constituents from {URL}, retrieved {date.today()}\n")
        out.to_csv(f, index=False)
    tickers = out["ticker"]
    print(f"{len(tickers)} tickers saved to {UNIVERSE_FILE}")


if __name__ == "__main__":
    main()
