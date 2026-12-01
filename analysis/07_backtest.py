"""Backtest: every sentiment method drives the same trading rule; compare them
with each other and with simple baselines.

Run:  .venv/Scripts/python analysis/07_backtest.py [--cost-bps 5]
In:   data/interim/events.parquet, data/interim/predictions/*.parquet, data/raw/prices.parquet
Out:  results/backtest_metrics.csv, data/interim/equity_curves.parquet, data/interim/trades.parquet

Rule
- Signal of an article: positive -> long (+1), neutral -> nothing, negative -> short (-1).
- Several articles about the same stock with the same entry day are netted: the
  position follows the sign of the summed signals (one trade per stock and day).
- The position opens at the open of the entry day (see 04_prepare_events.py) and
  closes at the close h trading days later counting the entry day (h = 3, 5, 10).
- Costs: cost-bps per side (default 5 bp, i.e. 0.1 % per round trip); no borrow fee for shorts.
- Portfolio: on each day the capital is split equally over all open positions
  (fully invested while any position is open, in cash otherwise).
- Robustness ("lag1"): the same trades, opened one trading day later.
Prices are adjusted for splits and dividends (open scaled by adj_close / close).

Baselines: buy and hold QQQ and SPY; "always long" = go long on every stock-day
that has news, whatever the sentiment (the market drifted up in this period).
"""
import argparse

import numpy as np
import pandas as pd

from common import BENCHMARKS, HORIZONS, INTERIM, RAW, ROOT

PRED = INTERIM / "predictions"
SIGN = {"positive": 1, "neutral": 0, "negative": -1}


def load_prices() -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(RAW / "prices.parquet")
    p["adj_open"] = p.open * p.adj_close / p.close
    days = pd.DatetimeIndex(sorted(p.loc[p.ticker == "QQQ", "date"].unique()))
    aopen = p.pivot(index="date", columns="ticker", values="adj_open").reindex(days)
    aclose = p.pivot(index="date", columns="ticker", values="adj_close").reindex(days)
    return days, aopen, aclose


def make_trades(sig: pd.DataFrame, days, aopen, aclose, h: int, lag: int, cost: float) -> pd.DataFrame:
    """sig: ticker, entry_date, signal (net, non-zero). Returns one row per trade."""
    t = sig.copy()
    t["e"] = days.get_indexer(t.entry_date) + lag
    t["x"] = t.e + h - 1
    t = t[(t.e >= 0) & (t.x < len(days))]
    j = aclose.columns.get_indexer(t.ticker)
    entry = aopen.values[t.e.values, j]
    exit_ = aclose.values[t.x.values, j]
    t["ret"] = t.signal * (exit_ / entry - 1) - 2 * cost
    t["j"] = j
    return t[np.isfinite(t.ret)]


def daily_portfolio(trades: pd.DataFrame, h: int, cost: float, aopen, aclose, n_days: int) -> np.ndarray:
    """Equal-weight daily return over the open positions."""
    if trades.empty:
        return np.zeros(n_days)
    o, c = aopen.values, aclose.values
    cc = np.full_like(c, np.nan)
    cc[1:] = c[1:] / c[:-1] - 1
    e, j, s = trades.e.values, trades.j.values, trades.signal.values
    rows_t, rows_r = [], []
    for k in range(h):
        t = e + k
        r = (c[e, j] / o[e, j] - 1) if k == 0 else cc[t, j]
        r = s * r
        if k == 0:
            r = r - cost
        if k == h - 1:
            r = r - cost
        rows_t.append(t)
        rows_r.append(r)
    df = pd.DataFrame({"t": np.concatenate(rows_t), "r": np.concatenate(rows_r)}).dropna()
    daily = df.groupby("t").r.mean()
    out = np.zeros(n_days)
    out[daily.index.values] = daily.values
    return out


def metrics(trades: pd.DataFrame, daily: np.ndarray, active_from: int) -> dict:
    d = daily[active_from:]
    equity = np.cumprod(1 + d)
    years = len(d) / 252
    peak = np.maximum.accumulate(equity)
    m = {"total_return": equity[-1] - 1,
         "annual_return": equity[-1] ** (1 / years) - 1,
         "annual_vol": d.std() * np.sqrt(252),
         "sharpe": d.mean() / d.std() * np.sqrt(252) if d.std() > 0 else np.nan,
         "max_drawdown": (equity / peak - 1).min()}
    if trades is not None and len(trades):
        r = trades.ret
        m.update({"trades": len(trades), "share_long": (trades.signal > 0).mean(),
                  "hit_rate": (r > 0).mean(), "mean_trade_return": r.mean(),
                  "t_stat": r.mean() / r.std() * np.sqrt(len(r)),
                  "mean_long": r[trades.signal > 0].mean(), "mean_short": r[trades.signal < 0].mean()})
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-bps", type=float, default=5)
    args = ap.parse_args()
    cost = args.cost_bps / 1e4

    days, aopen, aclose = load_prices()
    ev = pd.read_parquet(INTERIM / "events.parquet", columns=["id", "ticker", "entry_date"])
    first = days.get_indexer([ev.entry_date.min()])[0]

    signals = {}
    for f in sorted(PRED.glob("*.parquet")):
        lab = pd.read_parquet(f)
        s = ev.merge(lab, on=["id", "ticker"])
        if len(s) < 0.95 * len(ev):
            print(f"skip {f.stem}: only {len(s):,} of {len(ev):,} events classified")
            continue
        s["signal"] = s.label.map(SIGN)
        signals[f.stem] = s
    always = ev.assign(signal=1)
    signals["baseline: always long"] = always

    rows, curves, all_trades = [], {}, []
    for name, s in signals.items():
        net = s.groupby(["ticker", "entry_date"]).signal.sum().apply(np.sign).rename("signal").reset_index()
        net = net[net.signal != 0]
        for h in HORIZONS:
            for lag in [0, 1]:
                tr = make_trades(net, days, aopen, aclose, h, lag, cost)
                daily = daily_portfolio(tr, h, cost, aopen, aclose, len(days))
                variant = "main" if lag == 0 else "lag1"
                rows.append({"method": name, "horizon": h, "variant": variant,
                             **metrics(tr, daily, first)})
                if lag == 0:
                    curves[(name, h)] = np.cumprod(1 + daily[first:])
                    all_trades.append(tr.assign(method=name, horizon=h)
                                      [["method", "horizon", "ticker", "entry_date", "signal", "ret"]])
    for b in BENCHMARKS:
        r = aclose[b].pct_change().fillna(0).values
        for h in HORIZONS:
            rows.append({"method": f"baseline: buy and hold {b}", "horizon": h, "variant": "main",
                         **metrics(None, r, first)})
            curves[(f"baseline: buy and hold {b}", h)] = np.cumprod(1 + r[first:])

    res = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    res.round(6).to_csv(ROOT / "results" / "backtest_metrics.csv", index=False)
    eq = pd.DataFrame({f"{m}|{h}": v for (m, h), v in curves.items()}, index=days[first:])
    eq.to_parquet(INTERIM / "equity_curves.parquet")
    pd.concat(all_trades).to_parquet(INTERIM / "trades.parquet")

    show = res[res.variant == "main"].pivot(index="method", columns="horizon", values="sharpe").round(2)
    print("Sharpe ratio (main variant), by holding period in trading days:\n" + show.to_string())
    show = res[res.variant == "main"].pivot(index="method", columns="horizon", values="total_return")
    print("\nTotal return:\n" + (show * 100).round(1).astype(str).add(" %").to_string())


if __name__ == "__main__":
    main()
