"""Download daily prices for the Nasdaq-100 plus the benchmarks QQQ and SPY.

Run:  .venv/Scripts/python analysis/02_download_prices.py [TICKER ...]
Without arguments the tickers come from analysis/nasdaq100.csv (01_universe.py).
The period is START..END from common.py. Output: data/raw/prices.parquet in long
format (date, ticker, open, high, low, close, adj_close, volume) and a list of
tickers Yahoo Finance could not deliver.
"""
import sys

import pandas as pd
import yfinance as yf

from common import BENCHMARKS, END, RAW, START, load_universe

COLS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]


def tidy(d: pd.DataFrame, ticker: str) -> pd.DataFrame:
    d = d.dropna(how="all")
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    d = d.rename(columns=lambda c: c.lower().replace(" ", "_")).reset_index()
    d = d.rename(columns={"Date": "date"})
    d["ticker"] = ticker
    return d[COLS]


def main() -> None:
    tickers = sorted(set(sys.argv[1:] or load_universe()) | set(BENCHMARKS))
    raw = yf.download(tickers, start=START, end=END, auto_adjust=False,
                      group_by="ticker", progress=False, threads=True)
    frames, missing = [], []
    for t in tickers:
        if t in raw.columns.get_level_values(0) and not raw[t].dropna(how="all").empty:
            frames.append(tidy(raw[t], t))
        else:
            missing.append(t)
    # Bulk downloads sometimes drop a ticker (timeouts); retry those one by one.
    for t in list(missing):
        d = yf.Ticker(t).history(start=START, end=END, auto_adjust=False)
        if not d.empty:
            frames.append(tidy(d, t))
            missing.remove(t)
    prices = pd.concat(frames, ignore_index=True)
    out = RAW / "prices.parquet"
    prices.to_parquet(out)

    span = prices.groupby("ticker").date.agg(["min", "max", "count"])
    print(span.describe(include="all").to_string())
    late = span[span["min"] > pd.Timestamp(START) + pd.Timedelta(days=7)]
    print("listed after the start:", late.index.tolist() or "none")
    print(f"\n{prices.ticker.nunique()} tickers saved to {out}")
    print("missing at Yahoo:", missing or "none")


if __name__ == "__main__":
    main()
