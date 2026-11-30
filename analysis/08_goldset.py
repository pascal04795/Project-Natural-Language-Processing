"""Own gold set: 100 headlines, labelled by both team members independently.

Run:  .venv/Scripts/python analysis/08_goldset.py make    (once: draws the sample)
      .venv/Scripts/python analysis/08_goldset.py score   (after both have labelled)

make  writes goldset/labels_person1.csv and goldset/labels_person2.csv with the same
      100 headlines in different orders. Each of you fills the column "label" with
      positive / neutral / negative, without looking at the other file. The question
      is: "Would an investor in this stock read the headline as good, bad or neither?"
score reports the agreement (Cohen's kappa) and writes goldset/disagreements.csv.
      Discuss those headlines, put the agreed label into its column "gold" and run
      score again: then every method is measured against the gold set
      (results/goldset_metrics.csv).
"""
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from common import INTERIM, ROOT

DIR = ROOT / "goldset"
N = 100
LABELS = {"positive", "neutral", "negative"}


def make() -> None:
    DIR.mkdir(exist_ok=True)
    if (DIR / "labels_person1.csv").exists():
        sys.exit("goldset already exists; delete goldset/ to draw a new sample")
    ev = pd.read_parquet(INTERIM / "events.parquet", columns=["id", "ticker", "headline"])
    s = ev.sample(N, random_state=2026).assign(label="")
    s.sample(frac=1, random_state=1).to_csv(DIR / "labels_person1.csv", index=False)
    s.sample(frac=1, random_state=2).to_csv(DIR / "labels_person2.csv", index=False)
    print(f"{N} headlines written to {DIR}")


def score() -> None:
    a = pd.read_csv(DIR / "labels_person1.csv")
    b = pd.read_csv(DIR / "labels_person2.csv")
    m = a.merge(b[["id", "ticker", "label"]], on=["id", "ticker"], suffixes=("_1", "_2"))
    for c in ["label_1", "label_2"]:
        m[c] = m[c].astype(str).str.strip().str.lower()
        bad = m[~m[c].isin(LABELS)]
        if len(bad):
            sys.exit(f"{c}: {len(bad)} rows without a valid label, e.g. {bad.headline.iloc[0]!r}")
    kappa = cohen_kappa_score(m.label_1, m.label_2)
    print(f"agreement: {(m.label_1 == m.label_2).mean():.0%}, Cohen's kappa {kappa:.2f}")
    print(pd.crosstab(m.label_1, m.label_2).to_string())

    path = DIR / "disagreements.csv"
    if path.exists():
        resolved = pd.read_csv(path)[["id", "ticker", "gold"]]
    else:
        resolved = m.loc[m.label_1 != m.label_2, ["id", "ticker", "headline", "label_1", "label_2"]].assign(gold="")
        resolved.to_csv(path, index=False)
        print(f"{len(resolved)} disagreements written to {path}; fill in 'gold' and run again")
        return
    m = m.merge(resolved, on=["id", "ticker"], how="left")
    m["gold"] = m.gold.where(m.label_1 != m.label_2, m.label_1).astype(str).str.strip().str.lower()

    # Reference labels the methods are measured against. Without resolved disagreements
    # there is no full gold set: then the headlines both labelled the same way (consensus)
    # are the reference, and each person's own labels are shown for comparison.
    refs = {}
    if m.gold.isin(LABELS).all():
        refs["gold (disagreements resolved)"] = m.assign(ref=m.gold)
    else:
        print("disagreements not resolved: measuring against the consensus headlines instead")
    refs["consensus (both labelled the same)"] = m[m.label_1 == m.label_2].assign(ref=m.label_1)
    refs["person 1"] = m.assign(ref=m.label_1)
    refs["person 2"] = m.assign(ref=m.label_2)

    rows = []
    for f in sorted((INTERIM / "predictions").glob("*.parquet")):
        pred = pd.read_parquet(f)
        for ref_name, r in refs.items():
            p = r.merge(pred, on=["id", "ticker"])
            if len(p) < len(r):
                print(f"skip {f.stem}: not all gold headlines classified")
                break
            rows.append({"method": f.stem, "reference": ref_name, "n": len(p),
                         "accuracy": accuracy_score(p.ref, p.label),
                         "macro_f1": f1_score(p.ref, p.label, average="macro")})
    res = pd.DataFrame(rows).round(3)
    res.to_csv(ROOT / "results" / "goldset_metrics.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "score"]()
