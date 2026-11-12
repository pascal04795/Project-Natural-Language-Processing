"""Turn the Alpaca news into trade events: one row per (article, stock) with the
day the position opens.

Run:  .venv/Scripts/python analysis/04_prepare_events.py
In:   data/raw/alpaca_news/*.parquet, data/raw/prices.parquet, analysis/nasdaq100.csv
Out:  data/interim/events.parquet, results/data_preparation.txt

Steps
1. Drop duplicate articles (same id; the API can return an article in two months
   when it was updated later) and keep only stocks of our universe.
2. Relevance: an article is tagged with every stock it mentions anywhere. We keep
   a pair (article, stock) only when the headline names the company or its ticker.
3. Timing: Alpaca gives the publication time to the second. A position opens at
   the first market open (9:30 New York time) after publication: news before the
   open trades the same day, news during or after trading hours the next day.
4. Repeated headlines (same stock, same text) are dropped, keeping the first.
"""
import re

import pandas as pd

from common import INTERIM, RAW, ROOT, START, UNIVERSE_FILE

NY = "America/New_York"

# Names a headline uses besides the cleaned company name. Case-sensitive.
ALIASES = {
    "GOOG": ["Alphabet", "Google"], "GOOGL": ["Alphabet", "Google"],
    "META": ["Meta", "Facebook", "Instagram", "WhatsApp"], "AMD": ["AMD"],
    "NVDA": ["Nvidia", "NVIDIA"], "ADP": ["ADP"], "KLAC": ["KLA"], "TMUS": ["T-Mobile"],
    "TTWO": ["Take-Two"], "ORLY": ["O'Reilly"], "MSTR": ["MicroStrategy"],
    "MELI": ["MercadoLibre", "Mercado Libre"], "KDP": ["Keurig"], "CCEP": ["Coca-Cola Europacific"],
    "GEHC": ["GE HealthCare", "GE Healthcare"], "PCAR": ["PACCAR", "Paccar"], "SNDK": ["SanDisk", "Sandisk"],
    "ARM": ["Arm"], "MNST": ["Monster Beverage"], "BKNG": ["Booking Holdings", "Booking.com"],
    "AMZN": ["Amazon", "AWS"], "MSFT": ["Microsoft"], "AAPL": ["Apple", "iPhone"],
    "TSLA": ["Tesla"], "NFLX": ["Netflix"], "PEP": ["PepsiCo", "Pepsi"], "WMT": ["Walmart"],
    "INTC": ["Intel"], "CSCO": ["Cisco"], "QCOM": ["Qualcomm"], "AVGO": ["Broadcom"],
    "CMCSA": ["Comcast"], "COST": ["Costco"], "SBUX": ["Starbucks"], "PYPL": ["PayPal"],
    "CRWD": ["CrowdStrike"], "PLTR": ["Palantir"], "PANW": ["Palo Alto Networks"],
    "HON": ["Honeywell"], "HONA": ["Honeywell Aerospace"], "SPCX": ["SpaceX"],
}
SUFFIXES = r"(,? Inc\.?| \(Class [AC]\)| Corporation| plc| Holdings?| Group| Platforms| Technologies"
SUFFIXES += r"| Technology| Pharmaceuticals| Sciences| International| Systems| Laboratories| Enterprise)$"


def name_patterns() -> dict[str, re.Pattern]:
    uni = pd.read_csv(UNIVERSE_FILE, comment="#")
    pats = {}
    for t, company in zip(uni.ticker, uni.company):
        name = company
        while re.search(SUFFIXES, name):
            name = re.sub(SUFFIXES, "", name)
        names = {company.replace(" (Class A)", "").replace(" (Class C)", ""), name, *ALIASES.get(t, [])}
        alts = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
        # Ticker only in capitals ("AAPL", "$AAPL"), names as whole words.
        pats[t] = re.compile(rf"(?<![\w-])(?:{alts}|\$?{re.escape(t)})(?![\w-])")
    return pats


def load_news() -> pd.DataFrame:
    files = sorted((RAW / "alpaca_news").glob("*.parquet"))
    news = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    news = news.sort_values("updated_at").drop_duplicates("id", keep="last")
    # The API selects by update time, so a few old articles that were edited later come along.
    return news[news.created_at >= pd.Timestamp(START, tz="UTC")]


def entry_days(created_at: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """First trading day whose 9:30 open lies after the publication time."""
    local = created_at.dt.tz_convert(NY)
    day = local.dt.tz_localize(None).dt.normalize()
    after_open = local.dt.hour * 60 + local.dt.minute >= 9 * 60 + 30
    candidate = day + pd.to_timedelta(after_open.astype(int), unit="D")
    idx = trading_days.searchsorted(candidate.values)
    out = pd.Series(pd.NaT, index=created_at.index, dtype="datetime64[ns]")
    ok = idx < len(trading_days)
    out[ok] = trading_days[idx[ok]]
    return out


def main() -> None:
    report = []

    def log(msg: str) -> None:
        print(msg)
        report.append(msg)

    news = load_news()
    log(f"articles (unique ids): {len(news):,}, {news.created_at.min():%Y-%m-%d} .. {news.created_at.max():%Y-%m-%d}")
    log(f"stocks per article: median {news.symbols.str.len().median():.0f}, "
        f"share with more than 5: {(news.symbols.str.len() > 5).mean():.1%}")

    pats = name_patterns()
    pairs = news.explode("symbols").rename(columns={"symbols": "ticker"})
    pairs = pairs[pairs.ticker.isin(pats)]
    log(f"(article, stock) pairs in the universe: {len(pairs):,}")

    pairs["relevant"] = [bool(pats[t].search(h)) for t, h in zip(pairs.ticker, pairs.headline)]
    log(f"headline names the stock: {pairs.relevant.mean():.1%}")
    ev = pairs[pairs.relevant].copy()

    before = len(ev)
    ev = ev.sort_values("created_at").drop_duplicates(["ticker", "headline"], keep="first")
    log(f"repeated headlines dropped: {before - len(ev):,}")

    prices = pd.read_parquet(RAW / "prices.parquet")
    trading_days = pd.DatetimeIndex(sorted(prices.loc[prices.ticker == "QQQ", "date"].unique()))
    ev["entry_date"] = entry_days(ev.created_at, trading_days)
    local = ev.created_at.dt.tz_convert(NY)
    minutes = local.dt.hour * 60 + local.dt.minute
    session = pd.cut(minutes, [-1, 569, 959, 24 * 60], labels=["before open", "market hours", "after close"])
    log("publication time (New York): " + ", ".join(f"{k} {v:.0%}" for k, v in
                                                   session.value_counts(normalize=True).items()))
    log(f"weekend or holiday publications: {(~local.dt.tz_localize(None).dt.normalize().isin(trading_days)).mean():.1%}")

    has_price = set(prices.ticker)
    ev = ev[ev.entry_date.notna() & ev.ticker.isin(has_price)]
    cols = ["id", "ticker", "created_at", "entry_date", "headline", "summary", "source", "author", "url"]
    ev = ev[cols].sort_values(["entry_date", "ticker"]).reset_index(drop=True)
    ev.to_parquet(INTERIM / "events.parquet")
    log(f"events saved: {len(ev):,} for {ev.ticker.nunique()} stocks")
    per_stock = ev.ticker.value_counts()
    log(f"events per stock: median {per_stock.median():.0f}, min {per_stock.min()} ({per_stock.idxmin()}), "
        f"max {per_stock.max()} ({per_stock.idxmax()})")
    log("per year: " + ", ".join(f"{y}: {n:,}" for y, n in ev.entry_date.dt.year.value_counts().sort_index().items()))

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_preparation.txt").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
