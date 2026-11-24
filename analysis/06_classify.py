"""Run the sentiment methods over all event headlines and cache the labels.

Run:  .venv/Scripts/python analysis/06_classify.py [--methods vader lm nb finbert llm-zero llm-few]
                                                   [--model qwen3.5:9b] [--batch 20] [--sample N]
Default methods: the fast ones (vader lm nb). FinBERT and the LLM belong on the PC
with the GPU (see run_on_pc.ps1); the LLM needs a running Ollama.

Labels go to data/interim/predictions/<method>.parquet (columns id, ticker, label).
Rows already there are skipped, so a long LLM run can be stopped and resumed.
--sample N classifies only a random sample of N events (for a quick test).
--batch N sends N headlines per LLM request (default 20; 1 = one request per headline).
The file name carries it (llm-few_qwen3.5-9b_b20), so runs with different settings never mix.
"""
import argparse
import time

import pandas as pd

import sentiment as S
from common import INTERIM, few_shot_examples, load_phrasebank

PRED = INTERIM / "predictions"
CHUNK = 2000  # rows per saved batch


def method_fns(model: str, batch: int) -> dict:
    pb = load_phrasebank()
    nb = S.NaiveBayes().fit(pb.text.tolist(), pb.label.tolist())  # all of PhraseBank for training
    examples = few_shot_examples(pb)
    tag = llm_tag(model, batch)
    return {
        "vader": lambda ev: S.vader(ev.headline.tolist()),
        "lm": lambda ev: S.loughran_mcdonald(ev.headline.tolist()),
        "nb": lambda ev: nb(ev.headline.tolist()),
        "finbert": lambda ev: S.finbert(ev.headline.tolist()),
        f"llm-zero_{tag}": lambda ev: S.llm(ev.headline.tolist(), model=model, tickers=ev.ticker.tolist(),
                                            batch=batch),
        f"llm-few_{tag}": lambda ev: S.llm(ev.headline.tolist(), model=model, tickers=ev.ticker.tolist(),
                                           examples=examples, batch=batch),
    }


def llm_tag(model: str, batch: int) -> str:
    return model.replace(":", "-").replace("/", "-") + (f"_b{batch}" if batch > 1 else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=["vader", "lm", "nb"])
    ap.add_argument("--model", default="qwen3.5:9b", help="Ollama model for llm-zero / llm-few")
    ap.add_argument("--batch", type=int, default=20, help="headlines per LLM request")
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args()

    ev = pd.read_parquet(INTERIM / "events.parquet", columns=["id", "ticker", "headline"])
    if args.sample:
        ev = ev.sample(args.sample, random_state=0)
    fns = method_fns(args.model, args.batch)
    tag = llm_tag(args.model, args.batch)
    PRED.mkdir(parents=True, exist_ok=True)

    for m in args.methods:
        name = f"{m}_{tag}" if m.startswith("llm") else m
        path = PRED / f"{name}.parquet"
        done = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["id", "ticker", "label"])
        todo = ev.merge(done[["id", "ticker"]], on=["id", "ticker"], how="left", indicator=True)
        todo = todo[todo["_merge"] == "left_only"].drop(columns="_merge")
        print(f"{name}: {len(done):,} cached, {len(todo):,} to do")
        t0 = time.time()
        for i in range(0, len(todo), CHUNK):
            part = todo.iloc[i:i + CHUNK]
            part = part.assign(label=fns[name](part))[["id", "ticker", "label"]]
            done = pd.concat([done, part], ignore_index=True)
            done.to_parquet(path)
            rate = (i + len(part)) / (time.time() - t0)
            print(f"  {i + len(part):,}/{len(todo):,}  ({rate:.1f} headlines/s)")
        print(f"  labels: {done.label.value_counts(normalize=True).round(3).to_dict()}")


if __name__ == "__main__":
    main()
