"""Shared paths and settings for the analysis scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
UNIVERSE_FILE = ROOT / "analysis" / "nasdaq100.csv"
# data/ is not in git, so a fresh clone has none of these folders yet.
for _d in (RAW, INTERIM, ROOT / "results"):
    _d.mkdir(parents=True, exist_ok=True)

# Backtest period: the latest three years. Prices run a few weeks past the last
# news day so that the 10-day horizon can be closed.
START = "2023-11-01"
END = "2026-11-12"
BENCHMARKS = ["QQQ", "SPY"]
HORIZONS = [3, 5, 10]  # trading days


def load_universe() -> list[str]:
    """Tickers of the Nasdaq-100 as saved by 01_universe.py."""
    import pandas as pd
    return pd.read_csv(UNIVERSE_FILE, comment="#")["ticker"].tolist()


PHRASEBANK = RAW / "phrasebank" / "FinancialPhraseBank-v1.0"


def load_phrasebank(name: str = "Sentences_50Agree.txt"):
    """Financial PhraseBank as a DataFrame with columns text, label."""
    import pandas as pd
    rows = [line.rsplit("@", 1) for line in
            (PHRASEBANK / name).read_text(encoding="latin1").splitlines() if "@" in line]
    df = pd.DataFrame(rows, columns=["text", "label"])
    df["label"] = df["label"].str.strip()
    return df.drop_duplicates("text").reset_index(drop=True)


def few_shot_examples(train, per_class: int = 2) -> list[tuple[str, str]]:
    """A fixed handful of labelled PhraseBank sentences for few-shot prompts."""
    ex = train.groupby("label", group_keys=False).sample(per_class, random_state=1)
    return list(ex.sample(frac=1, random_state=1)[["text", "label"]].itertuples(index=False, name=None))
