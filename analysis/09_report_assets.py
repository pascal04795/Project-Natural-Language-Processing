"""Figures and LaTeX tables for the report (chapters 3.2, 4 and 5, and the appendix).

Run:  .venv/Scripts/python analysis/09_report_assets.py
In:   results/*.csv, data/interim/{events,equity_curves}.parquet, data/interim/predictions/,
      data/raw/prices.parquet, goldset/labels_person*.csv
Out:  report/abbildungen/*.pdf   figures (vector, for \\includegraphics)
      report/tabellen/*.tex      tables (for \\input), German number format
It also prints the numbers the chapter texts quote, so they can be checked after a re-run.
"""
import random
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sentiment as S  # noqa: E402
from common import INTERIM, RAW, ROOT, few_shot_examples, load_phrasebank  # noqa: E402

OUT = ROOT / "report"
FIG, TAB = OUT / "abbildungen", OUT / "tabellen"
PRED = INTERIM / "predictions"
LLM_TAG = "qwen3.5-9b_b20"

# key -> name in the report; the order is the order of every table
METHODS = {
    "vader": "VADER",
    "lm": "Loughran-McDonald",
    "nb": "Naive Bayes",
    "finbert": "FinBERT",
    f"llm-zero_{LLM_TAG}": "LLM Zero-Shot",
    f"llm-few_{LLM_TAG}": "LLM Few-Shot",
}
BASELINES = {
    "baseline: always long": "Immer long",
    "baseline: buy and hold QQQ": "Buy-and-Hold QQQ",
    "baseline: buy and hold SPY": "Buy-and-Hold SPY",
}
PHRASEBANK_NAMES = {  # method names in results/phrasebank_metrics.csv
    "vader": "lexicon: VADER",
    "lm": "lexicon: Loughran-McDonald",
    "nb": "trained: Naive Bayes (TF-IDF)",
    "finbert": "trained: FinBERT (saw PhraseBank in training)",
    f"llm-zero_{LLM_TAG}": "LLM: qwen3.5:9b zero-shot, 20 per request",
    f"llm-few_{LLM_TAG}": "LLM: qwen3.5:9b few-shot, 20 per request",
}
SYMBOL = {"positive": "+", "neutral": "0", "negative": "$-$"}

# Chart colours: the first five slots of the validated categorical order (dataviz
# reference palette, light mode), in this fixed method order; baselines in neutral greys.
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LINE_COLORS = {"nb": "#2a78d6", "finbert": "#eb6834", f"llm-few_{LLM_TAG}": "#1baf7a",
               "vader": "#eda100", "lm": "#e87ba4"}
POINT = "#2a78d6"


# ---------------------------------------------------------------- formatting
def num(x: float, nd: int = 2) -> str:
    """German decimal comma; minus sign in math mode so it is a real minus."""
    if pd.isna(x):
        return "--"
    s = f"{abs(x):.{nd}f}".replace(".", ",")
    return f"$-${s}" if round(x, nd) < 0 else s


def pct(x: float, nd: int = 1) -> str:
    return "--" if pd.isna(x) else num(100 * x, nd) + r"\,\%"


def thousands(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def tex_escape(s: str) -> str:
    s = s.replace("\ufffd", "--").replace("\u2014", "--").replace("\u2013", "--")
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    return re.sub(r'"([^"]*)"', r"\\glqq{}\1\\grqq{}", s)


def write(name: str, text: str) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text(text.strip() + "\n", encoding="utf-8", newline="\n")
    print("  ->", (TAB / name).relative_to(ROOT))


# ---------------------------------------------------------------- data
def load_events_with_labels() -> pd.DataFrame:
    ev = pd.read_parquet(INTERIM / "events.parquet", columns=["id", "ticker", "entry_date", "headline"])
    for key in METHODS:
        lab = pd.read_parquet(PRED / f"{key}.parquet").rename(columns={"label": key})
        ev = ev.merge(lab, on=["id", "ticker"], how="left")
    return ev


def forward_returns(ev: pd.DataFrame, h: int = 5) -> np.ndarray:
    """Raw return of every event: open of the entry day to the close h trading days later
    (counting the entry day), no costs, not netted - the same prices as the backtest."""
    p = pd.read_parquet(RAW / "prices.parquet")
    p["adj_open"] = p.open * p.adj_close / p.close
    days = pd.DatetimeIndex(sorted(p.loc[p.ticker == "QQQ", "date"].unique()))
    ao = p.pivot(index="date", columns="ticker", values="adj_open").reindex(days)
    ac = p.pivot(index="date", columns="ticker", values="adj_close").reindex(days)
    e, j = days.get_indexer(ev.entry_date), ac.columns.get_indexer(ev.ticker)
    x = e + h - 1
    ok = (e >= 0) & (x < len(days)) & (j >= 0)
    r = np.full(len(ev), np.nan)
    r[ok] = ac.values[x[ok], j[ok]] / ao.values[e[ok], j[ok]] - 1
    return r


def consensus_gold() -> pd.DataFrame:
    a = pd.read_csv(ROOT / "goldset" / "labels_person1.csv")
    b = pd.read_csv(ROOT / "goldset" / "labels_person2.csv")
    m = a.merge(b[["id", "ticker", "label"]], on=["id", "ticker"], suffixes=("_1", "_2"))
    return m[m.label_1 == m.label_2][["id", "ticker", "label_1"]].rename(columns={"label_1": "gold"})


# ---------------------------------------------------------------- figures
def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "pdf.fonttype": 42, "axes.formatter.use_locale": False,
    })


def comma_axis(ax, axis: str = "y", nd: int = 1) -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.{nd}f}".replace(".", ",").replace("-", "\u2212"))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def figure_equity(preview_dir=None) -> None:
    eq = pd.read_parquet(INTERIM / "equity_curves.parquet")
    series = [(k, METHODS[k], LINE_COLORS[k], "-") for k in LINE_COLORS]
    series += [("baseline: always long", "Immer long", INK2, (0, (5, 2))),
               ("baseline: buy and hold QQQ", "Buy-and-Hold QQQ", "#8d8c88", (0, (1.2, 1.6)))]
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    ax.axhline(1, color=INK2, lw=0.6)
    lines = []
    for key, name, color, ls in series:
        y = eq[f"{key}|5"]
        (ln,) = ax.plot(eq.index, y, color=color, lw=1.5 if ls == "-" else 1.3, ls=ls, label=name)
        lines.append((y.iloc[-1], ln))
    lines.sort(key=lambda t: -t[0])  # legend from top to bottom = order at the right end
    ax.legend([ln for _, ln in lines], [ln.get_label() for _, ln in lines], loc="upper left",
              frameon=False, ncol=1, handlelength=2.6)
    ax.set_ylabel("Wert von 1 Einheit Startkapital")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(eq.index[0], eq.index[-1])
    comma_axis(ax, "y", 1)
    fig.tight_layout()
    save(fig, "equity_5_tage", preview_dir)


def figure_accuracy_vs_sharpe(pb: pd.DataFrame, gold: pd.DataFrame, bt: pd.DataFrame, preview_dir=None) -> None:
    sharpe = bt.set_index("method").sharpe
    f1_pb = {k: pb[(pb.method == v) & (pb.subset == "all")].macro_f1.iloc[0] for k, v in PHRASEBANK_NAMES.items()}
    f1_gold = gold.set_index("method").macro_f1.to_dict()
    # label offsets in points (dx, dy, ha) so the names do not collide
    offs = {
        "a": {"vader": (6, -3, "left"), "lm": (6, -3, "left"), "nb": (6, -3, "left"),
              "finbert": (6, 0, "left"), f"llm-zero_{LLM_TAG}": (6, -11, "left"),
              f"llm-few_{LLM_TAG}": (-6, 2, "right")},
        "b": {"vader": (6, -3, "left"), "lm": (6, -3, "left"), "nb": (6, -3, "left"),
              "finbert": (-6, -1, "right"), f"llm-zero_{LLM_TAG}": (6, -11, "left"),
              f"llm-few_{LLM_TAG}": (6, -1, "left")},
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for ax, (panel, f1, title) in zip(axes, [("a", f1_pb, "(a) PhraseBank-Testset (n = 968)"),
                                             ("b", f1_gold, "(b) Gold-Set, Konsens (n = 45)")]):
        for ref, label, ls, dy, va in [("baseline: always long", "Immer long", (0, (5, 2)), 2, "bottom"),
                                       ("baseline: buy and hold QQQ", "QQQ", (0, (1.2, 1.6)), -2, "top")]:
            ax.axhline(sharpe[ref], color=INK2, lw=0.9, ls=ls)
            ax.annotate(label, (1.0, sharpe[ref]), xycoords=("axes fraction", "data"), xytext=(-3, dy),
                        textcoords="offset points", ha="right", va=va, fontsize=7, color=INK2)
        for key, name in METHODS.items():
            x, y = f1[key], sharpe[key]
            ax.scatter(x, y, s=34, color=POINT, edgecolor="white", linewidth=1.2, zorder=3)
            dx, dy, ha = offs[panel][key]
            ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7, color=INK)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("Macro-F1")
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(-1.15, 1.45)
        comma_axis(ax, "x", 1)
        comma_axis(ax, "y", 1)
    axes[0].set_ylabel("Sharpe-Ratio (5 Tage)")
    fig.tight_layout()
    save(fig, "genauigkeit_vs_sharpe", preview_dir)


def save(fig, name: str, preview_dir) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    if preview_dir:
        fig.savefig(f"{preview_dir}/{name}.png", dpi=200)
    plt.close(fig)
    print("  ->", (FIG / f"{name}.pdf").relative_to(ROOT))


# ---------------------------------------------------------------- tables
def table_classification(pb: pd.DataFrame, gold: pd.DataFrame, ev: pd.DataFrame) -> None:
    rows = []
    for key, name in METHODS.items():
        p = pb[pb.method == PHRASEBANK_NAMES[key]].set_index("subset").macro_f1
        g = gold.set_index("method").macro_f1[key]
        share = ev[key].value_counts(normalize=True)
        rows.append(f"{name} & {num(p['all'])} & {num(p['all agree'])} & {num(g)} & "
                    f"{pct(share.get('positive', 0), 0)} & {pct(share.get('neutral', 0), 0)} & "
                    f"{pct(share.get('negative', 0), 0)} \\\\")
    write("tab_klassifikation.tex", r"""
\begin{table}[htbp]
  \centering
  \caption{Klassifikationsgüte (Macro-F1) auf der PhraseBank und dem eigenen Gold-Set sowie Anteil der Labels auf allen 84.301 Schlagzeilen}
  \label{tab:klassifikation}
  \footnotesize
  \begin{tabular}{lcccccc}
    \toprule
    & \multicolumn{2}{c}{PhraseBank-Testset} & Gold-Set & \multicolumn{3}{c}{Labels auf allen Schlagzeilen} \\
    \cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-7}
    Methode & alle & einstimmig & Konsens & positiv & neutral & negativ \\
    & ($n=968$) & ($n=459$) & ($n=45$) & & & \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}

  \smallskip
  \parbox{\linewidth}{\scriptsize FinBERT wurde auf der PhraseBank feinabgestimmt, sein PhraseBank-Wert ist daher zu optimistisch. \glqq Einstimmig\grqq: Sätze, die alle Annotatoren gleich bewertet haben. LLM: 20 Schlagzeilen pro Anfrage.}
\end{table}
""")


def table_backtest(bt_all: pd.DataFrame) -> None:
    main = bt_all[bt_all.variant == "main"]
    sharpe = main.pivot(index="method", columns="horizon", values="sharpe")
    m5 = main[main.horizon == 5].set_index("method")
    rows = []
    for key, name in list(METHODS.items()) + list(BASELINES.items()):
        if key == "baseline: always long":
            rows.append(r"\midrule")
        r = m5.loc[key]
        rows.append(f"{name} & {num(sharpe.loc[key, 3])} & {num(sharpe.loc[key, 5])} & {num(sharpe.loc[key, 10])} & "
                    f"{pct(r.total_return, 0)} & {pct(r.max_drawdown, 0)} & {pct(r.share_long, 0)} & "
                    f"{pct(r.hit_rate)} & {pct(r.mean_long, 2)} & {pct(r.mean_short, 2)} \\\\")
    write("tab_backtest.tex", r"""
\begin{table}[htbp]
  \centering
  \caption{Backtest 01.11.2023--11.11.2026: Sharpe-Ratio nach Haltedauer und Kennzahlen bei 5 Handelstagen (nach 5 bp Kosten je Seite)}
  \label{tab:backtest}
  \footnotesize
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{lccccccccc}
    \toprule
    & \multicolumn{3}{c}{Sharpe-Ratio} & \multicolumn{6}{c}{Haltedauer 5 Handelstage} \\
    \cmidrule(lr){2-4}\cmidrule(lr){5-10}
    Strategie & 3 T. & 5 T. & 10 T. & Rendite & Max. DD & Long & Treffer & \O{} Long & \O{} Short \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}

  \smallskip
  \parbox{\linewidth}{\scriptsize Rendite: Gesamtrendite über den Zeitraum. Max.~DD: größter Kursrückgang vom Höchststand. Long: Anteil der Long-Trades. Treffer: Anteil der Trades mit Gewinn. \O{}~Long/\O{}~Short: mittlere Rendite je Long- bzw. Short-Trade. Sharpe-Ratio annualisiert, ohne risikofreien Zins.}
\end{table}
""")


def table_analysts(ev: pd.DataFrame) -> dict:
    up = ev.headline.str.contains(r"Raises Price Target|\bUpgrades\b", regex=True)
    down = ev.headline.str.contains(r"Lowers Price Target|\bDowngrades\b", regex=True)
    groups = {"up": (up & ~down, "positive", "negative"), "down": (down & ~up, "negative", "positive")}
    rows, stats = [], {"n_up": int((up & ~down).sum()), "n_down": int((down & ~up).sum()),
                       "n_mixed": int((up & down).sum())}
    for key, name in METHODS.items():
        cells = []
        for g, (mask, want, opp) in groups.items():
            s = ev.loc[mask, key]
            cells += [pct((s == want).mean(), 0), pct((s == opp).mean(), 0)]
            stats[(key, g)] = ((s == want).mean(), (s == opp).mean(), (s == "neutral").mean())
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    write("tab_analysten.tex", r"""
\begin{table}[htbp]
  \centering
  \caption{Analystenmeldungen: Anteil richtig und gegenteilig klassifizierter Schlagzeilen}
  \label{tab:analysten}
  \footnotesize
  \begin{tabular}{lcccc}
    \toprule
    & \multicolumn{2}{c}{Kursziel erhöht / Upgrade} & \multicolumn{2}{c}{Kursziel gesenkt / Downgrade} \\
    & \multicolumn{2}{c}{($n=""" + thousands(stats["n_up"]) + r"""$, erwartet: positiv)} & \multicolumn{2}{c}{($n=""" + thousands(stats["n_down"]) + r"""$, erwartet: negativ)} \\
    \cmidrule(lr){2-3}\cmidrule(lr){4-5}
    Methode & richtig & gegenteilig & richtig & gegenteilig \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}

  \smallskip
  \parbox{\linewidth}{\scriptsize Schlagzeilen mit \glqq Raises/Lowers Price Target\grqq{} oder \glqq Upgrades/Downgrades\grqq; """ + thousands(stats["n_mixed"]) + r""" Meldungen mit beiden Richtungen sind ausgenommen. Die Differenz zu 100\,\% ist jeweils \glqq neutral\grqq.}
\end{table}
""")
    return stats


EXAMPLES = [  # (headline fragment, ticker): consensus headlines that show one kind of error each
    ("Lowers Price Target to $142", "PCAR"),
    ("Can It Take A Bigger Bite Out Of Nvidia", "NVDA"),
    ("And The Stock Is Slipping", "MU"),
    ("Apple Store Down Ahead Of MacBook NEO", "AAPL"),
    ("How To Earn $500 A Month From Costco", "COST"),
    ("Funded by $3.8 Billion of Junk Bonds", "NVDA"),
]


def table_error_examples(ev: pd.DataFrame, gold: pd.DataFrame) -> None:
    g = gold.merge(ev, on=["id", "ticker"])
    rows = []
    for frag, ticker in EXAMPLES:
        r = g[(g.ticker == ticker) & g.headline.str.contains(frag, regex=False)]
        assert len(r) == 1, (frag, len(r))
        r = r.iloc[0]
        cells = []
        for key in METHODS:
            s = SYMBOL[r[key]]
            cells.append(s if r[key] == r.gold else r"\textbf{" + s + "}")
        rows.append(f"{tex_escape(r.headline)} ({r.ticker}) & {SYMBOL[r.gold]} & " + " & ".join(cells) + r" \\")
    write("tab_fehlerbeispiele.tex", r"""
\begin{table}[htbp]
  \centering
  \caption{Beispiele aus dem Gold-Set (Konsens): Labels der Methoden, Fehler fett}
  \label{tab:fehlerbeispiele}
  \footnotesize
  \setlength{\tabcolsep}{3.5pt}
  \begin{tabularx}{\linewidth}{Xccccccc}
    \toprule
    Schlagzeile (Ticker) & Gold & VADER & LM & NB & FinBERT & Zero & Few \\
    \midrule
""" + "\n    \\addlinespace\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabularx}

  \smallskip
  \parbox{\linewidth}{\scriptsize + positiv, 0 neutral, $-$ negativ. LM: Loughran-McDonald, NB: Naive Bayes, Zero/Few: LLM Zero-/Few-Shot.}
\end{table}
""")


def table_appendix_backtest(bt_all: pd.DataFrame) -> None:
    rows = []
    for key, name in list(METHODS.items()) + list(BASELINES.items()):
        if key == "baseline: always long":
            rows.append(r"\midrule")
        d = bt_all[bt_all.method == key].set_index(["variant", "horizon"])
        cells = [num(d.sharpe.get(("main", h))) for h in (3, 5, 10)]
        cells += [num(d.sharpe.get(("lag1", h))) if ("lag1", h) in d.index else "--" for h in (3, 5, 10)]
        cells += [pct(d.total_return.get(("main", h)), 0) for h in (3, 5, 10)]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    write("tab_anhang_backtest.tex", r"""
\begin{table}[htbp]
  \centering
  \caption{Backtest aller Methoden: Sharpe-Ratio mit Einstieg zur nächsten Eröffnung (Hauptvariante) und einen Handelstag später (lag1) sowie Gesamtrendite}
  \label{tab:anhang-backtest}
  \footnotesize
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{lccccccccc}
    \toprule
    & \multicolumn{3}{c}{Sharpe, Hauptvariante} & \multicolumn{3}{c}{Sharpe, lag1} & \multicolumn{3}{c}{Gesamtrendite} \\
    \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
    Strategie & 3 T. & 5 T. & 10 T. & 3 T. & 5 T. & 10 T. & 3 T. & 5 T. & 10 T. \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


def table_appendix_returns_by_label(ev: pd.DataFrame) -> dict:
    r = ev.r5
    rows, stats = [], {"all": (np.nanmean(r), int(np.isfinite(r).sum()))}
    for key, name in METHODS.items():
        cells = []
        for lab in ["positive", "neutral", "negative"]:
            x = r[ev[key] == lab]
            stats[(key, lab)] = (np.nanmean(x), int(np.isfinite(x).sum()))
            cells.append(f"{pct(np.nanmean(x), 2)} ({thousands(np.isfinite(x).sum())})")
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    write("tab_anhang_rendite_nach_label.tex", r"""
\begin{table}[htbp]
  \centering
  \caption{Mittlere Kursveränderung in den 5 Handelstagen nach einer Schlagzeile, getrennt nach dem Label der Methode (Anzahl Schlagzeilen in Klammern)}
  \label{tab:anhang-rendite}
  \footnotesize
  \begin{tabular}{lccc}
    \toprule
    Methode & positiv & neutral & negativ \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \midrule
    Alle Schlagzeilen & \multicolumn{3}{c}{""" + f"{pct(stats['all'][0], 2)} ({thousands(stats['all'][1])})" + r"""} \\
    \bottomrule
  \end{tabular}

  \smallskip
  \parbox{\linewidth}{\scriptsize Von der Eröffnung des Einstiegstags bis zum Schluss des fünften Handelstags, ohne Kosten und ohne Verrechnung mehrerer Meldungen; Kurse wie im Backtest.}
\end{table}
""")
    return stats


def table_appendix_batching(pb20: pd.DataFrame) -> dict:
    pb1 = pd.read_csv(ROOT / "results" / "phrasebank_metrics_one_per_request.csv")
    rows = []
    for variant in ["zero-shot", "few-shot"]:
        one = pb1[pb1.method == f"LLM: qwen3.5:9b {variant}"].set_index("subset")
        many = pb20[pb20.method == f"LLM: qwen3.5:9b {variant}, 20 per request"].set_index("subset")
        name = "LLM Zero-Shot" if variant == "zero-shot" else "LLM Few-Shot"
        for label, d in [("1 pro Anfrage", one), ("20 pro Anfrage", many)]:
            rows.append(f"{name}, {label} & {num(d.macro_f1['all'])} & {num(d.macro_f1['all agree'])} & "
                        f"{num(968 / d.seconds['all'], 1)} \\\\")
    single = pd.read_parquet(PRED / "llm-zero_qwen3.5-9b.parquet")
    batch = pd.read_parquet(PRED / f"llm-zero_{LLM_TAG}.parquet")
    j = single.merge(batch, on=["id", "ticker"], suffixes=("_1", "_20"))
    ct = pd.crosstab(j.label_1, j.label_20)  # rows: one per request, columns: 20 per request
    off = ct.stack()
    off = off[[a != b for a, b in off.index]].sort_values(ascending=False)
    (top_from, top_to), top_n = off.index[0], int(off.iloc[0])
    de_label = {"positive": "positiv", "neutral": "neutral", "negative": "negativ"}
    stats = {"n": len(j), "agree": (j.label_1 == j.label_20).mean(), "crosstab": ct,
             "top": f"{de_label[top_from]} $\\rightarrow$ {de_label[top_to]} ({top_n} Fälle)",
             "neutral_to_pos": int(ct.loc["neutral", "positive"]), "pos_to_neutral": int(ct.loc["positive", "neutral"])}
    write("tab_anhang_buendelung.tex", r"""
\begin{table}[htbp]
  \centering
  \caption{Einfluss der Bündelung: LLM mit einem Text bzw. 20 Texten pro Anfrage auf dem PhraseBank-Testset}
  \label{tab:anhang-buendelung}
  \footnotesize
  \begin{tabular}{lccc}
    \toprule
    & \multicolumn{2}{c}{Macro-F1} & Texte \\
    Variante & alle ($n=968$) & einstimmig ($n=459$) & pro Sekunde \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}

  \smallskip
  \parbox{\linewidth}{\scriptsize Auf """ + thousands(stats["n"]) + r""" Schlagzeilen, die im ersten Lauf einzeln klassifiziert wurden, vergibt die gebündelte Zero-Shot-Variante in """ + pct(stats["agree"], 0) + r""" der Fälle dasselbe Label; die häufigste Abweichung (einzeln $\rightarrow$ gebündelt) ist """ + stats["top"] + r""".}
\end{table}
""")
    return stats


def appendix_prompt(gold_ev: pd.DataFrame) -> None:
    """The messages of one few-shot request, exactly as sentiment.llm builds them (3 headlines)."""
    examples = few_shot_examples(load_phrasebank())  # the six examples of the headline run (06_classify.py)
    sample = gold_ev.sort_values("id").head(3)
    msgs = S._batch_messages(sample.headline.tolist(), sample.ticker.tolist(), examples)
    def ascii_safe(s: str) -> str:  # verbatim under pdfLaTeX: keep to plain ASCII
        for a, b in [("\ufffd", "-"), ("\u2014", "-"), ("\u2013", "-"), ("\u2019", "'"), ("\u2018", "'"),
                     ("\u201c", '"'), ("\u201d", '"')]:
            s = s.replace(a, b)
        return s.encode("ascii", "replace").decode().replace("?", "?")

    lines = []
    for msg in msgs:
        lines.append(f"[{msg['role']}]")
        for para in msg["content"].split("\n"):
            lines += textwrap.wrap(ascii_safe(para), 92, subsequent_indent="    ") or [""]
        lines.append("")
    schema = '{"labels": [3 x "positive" | "neutral" | "negative"]}  (JSON-Schema, minItems = maxItems = 3)'
    body = "\n".join(lines).rstrip() + "\n[assistant, erzwungenes Format]\n" + schema
    write("anhang_prompt.tex", r"""
{\footnotesize
\begin{verbatim}
""" + body + r"""
\end{verbatim}
}
""")
    rnd = list(examples)
    random.Random(0).shuffle(rnd)  # only for the console: the order the model sees
    print("  few-shot examples (model order):", [lab for _, lab in rnd])


# ---------------------------------------------------------------- main
def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def main() -> None:
    style()
    preview = None
    import os
    if os.getenv("PREVIEW_DIR"):
        preview = os.getenv("PREVIEW_DIR")

    pb = pd.read_csv(ROOT / "results" / "phrasebank_metrics.csv")
    gm = pd.read_csv(ROOT / "results" / "goldset_metrics.csv")
    gold_m = gm[gm.reference.str.startswith("consensus")]
    bt_all = pd.read_csv(ROOT / "results" / "backtest_metrics.csv")
    bt5 = bt_all[(bt_all.variant == "main") & (bt_all.horizon == 5)]
    ev = load_events_with_labels()
    ev["r5"] = forward_returns(ev, 5)
    gold = consensus_gold()

    print("figures")
    figure_equity(preview)
    figure_accuracy_vs_sharpe(pb, gold_m, bt5, preview)
    print("tables")
    table_classification(pb, gold_m, ev)
    table_backtest(bt_all)
    an = table_analysts(ev)
    table_error_examples(ev, gold)
    table_appendix_backtest(bt_all)
    rl = table_appendix_returns_by_label(ev)
    bs = table_appendix_batching(pb)
    appendix_prompt(gold.merge(ev[["id", "ticker", "headline"]], on=["id", "ticker"]))

    # numbers quoted in the chapter texts
    print("\nnumbers for the text")
    s5 = bt5.set_index("method")
    keys = list(METHODS)
    f1g = gold_m.set_index("method").macro_f1.reindex(keys)
    print(f"  Spearman F1(gold) vs Sharpe5: {spearman(f1g, s5.sharpe.reindex(keys)):.2f}")
    f1p = pd.Series({k: pb[(pb.method == v) & (pb.subset == 'all')].macro_f1.iloc[0] for k, v in PHRASEBANK_NAMES.items()})
    print(f"  Spearman F1(PhraseBank) vs Sharpe5: {spearman(f1p, s5.sharpe.reindex(keys)):.2f}")
    print(f"  Spearman share_long vs Sharpe5: {spearman(s5.share_long.reindex(keys), s5.sharpe.reindex(keys)):.2f}")
    errors = gold.merge(ev, on=["id", "ticker"])
    print("  errors on consensus (of %d):" % len(errors), {METHODS[k]: int((errors[k] != errors.gold).sum()) for k in keys})
    print(f"  analyst headlines: up {an['n_up']}, down {an['n_down']}, mixed {an['n_mixed']}, share of events "
          f"{(an['n_up'] + an['n_down']) / len(ev):.3f}")
    for k in keys:
        u, d = an[(k, "up")], an[(k, "down")]
        print(f"    {METHODS[k]:18s} up right {u[0]:.3f} opp {u[1]:.3f} neutral {u[2]:.3f} | "
              f"down right {d[0]:.3f} opp {d[1]:.3f} neutral {d[2]:.3f}")
    print(f"  mean r5 all events {rl['all'][0]:.4f} (n={rl['all'][1]})")
    for k in keys:
        print(f"    {METHODS[k]:18s} " + "  ".join(f"{lab[:3]} {rl[(k, lab)][0]:.4f}" for lab in ["positive", "neutral", "negative"]))
    print(f"  batching: agreement {bs['agree']:.3f} on {bs['n']}, neutral->pos {bs['neutral_to_pos']}, pos->neutral {bs['pos_to_neutral']}")
    print("  share labels (all headlines):")
    for k in keys:
        print(f"    {METHODS[k]:18s}", ev[k].value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
