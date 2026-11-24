"""Measure every sentiment method on a held-out test set of the Financial PhraseBank.

Run:  .venv/Scripts/python analysis/05_eval_phrasebank.py [--llm MODEL ...]
Without --llm only the lexicons, Naive Bayes and FinBERT run (no Ollama needed).
With --llm qwen3.5:9b (several models possible) the LLM runs zero-shot and
few-shot as well; Ollama must be running. --batch N puts N sentences into one
request (default 20, as in 06_classify.py); --batch 1 asks for each sentence on its own.

Split: Sentences_50Agree (4,846 sentences, label = majority of the annotators),
80 % train / 20 % test, stratified, seed 42. Naive Bayes trains on the train part,
the few-shot examples come from it as well. Scores are reported on the whole test
set and on its sentences all annotators agreed on.

Caveat: ProsusAI/finbert was fine-tuned on the Financial PhraseBank itself, so
its score here is optimistic; our own gold set of headlines is the fair test.
Output: results/phrasebank_metrics.csv, data/interim/phrasebank_predictions.parquet
"""
import argparse
import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import sentiment as S
from common import INTERIM, ROOT, few_shot_examples, load_phrasebank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", nargs="*", default=[], help="Ollama model names")
    ap.add_argument("--batch", type=int, default=20, help="texts per LLM request")
    args = ap.parse_args()

    data = load_phrasebank()
    all_agree = set(load_phrasebank("Sentences_AllAgree.txt").text)
    train, test = train_test_split(data, test_size=0.2, stratify=data.label, random_state=42)
    test = test.assign(all_agree=test.text.isin(all_agree))
    print(f"train {len(train):,}  test {len(test):,} (all agree: {test.all_agree.sum():,})")
    print("test labels:", test.label.value_counts().to_dict())

    texts = test.text.tolist()
    methods = {
        "lexicon: VADER": S.vader,
        "lexicon: Loughran-McDonald": S.loughran_mcdonald,
        "trained: Naive Bayes (TF-IDF)": S.NaiveBayes().fit(train.text.tolist(), train.label.tolist()),
        "trained: FinBERT (saw PhraseBank in training)": S.finbert,
    }
    examples = few_shot_examples(train)
    b = args.batch
    per = f"{b} per request" if b > 1 else "one per request"
    for m in args.llm:
        methods[f"LLM: {m} zero-shot, {per}"] = lambda t, m=m: S.llm(t, model=m, batch=b)
        methods[f"LLM: {m} few-shot, {per}"] = lambda t, m=m: S.llm(t, model=m, examples=examples, batch=b)

    preds, rows = {}, []
    for name, fn in methods.items():
        t0 = time.time()
        p = fn(texts)
        sec = time.time() - t0
        preds[name] = p
        for subset, mask in [("all", slice(None)), ("all agree", test.all_agree.values)]:
            y, yhat = test.label.values[mask], pd.Series(p).values[mask]
            rows.append({"method": name, "subset": subset, "n": len(y),
                         "accuracy": accuracy_score(y, yhat),
                         "macro_f1": f1_score(y, yhat, average="macro"),
                         "seconds": round(sec, 1)})
        print(f"{name:50s} acc {rows[-2]['accuracy']:.3f}  macro-F1 {rows[-2]['macro_f1']:.3f}  ({sec:.0f} s)")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics.round(3).to_csv(out / "phrasebank_metrics.csv", index=False)
    test.assign(**preds).to_parquet(INTERIM / "phrasebank_predictions.parquet")
    print("\n" + metrics.pivot(index="method", columns="subset", values="macro_f1").round(3).to_string())


if __name__ == "__main__":
    main()
