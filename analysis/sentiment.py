"""The sentiment classifiers we compare. Every one maps a list of texts to labels
"positive", "neutral" or "negative", so they can drive the same trading rule.

    lexicon : vader, loughran_mcdonald
    trained : NaiveBayes (TF-IDF, trained by us), finbert (pretrained, from the MLTradingBot repo)
    LLM     : llm (local model through Ollama, zero-shot or few-shot)
"""
from __future__ import annotations

import json
import os
import random

import numpy as np

LABELS = ["positive", "neutral", "negative"]


# ---------------------------------------------------------------- lexicon
def vader(texts: list[str], threshold: float = 0.05) -> list[str]:
    """VADER compound score; the usual cut-offs of +-0.05 decide the label."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    out = []
    for t in texts:
        c = sia.polarity_scores(t)["compound"]
        out.append("positive" if c >= threshold else "negative" if c <= -threshold else "neutral")
    return out


def loughran_mcdonald(texts: list[str]) -> list[str]:
    """Loughran-McDonald finance word lists: more positive than negative words -> positive."""
    import pysentiment2 as ps
    lm = ps.LM()
    out = []
    for t in texts:
        s = lm.get_score(lm.tokenize(t))
        diff = s["Positive"] - s["Negative"]
        out.append("positive" if diff > 0 else "negative" if diff < 0 else "neutral")
    return out


# ---------------------------------------------------------------- trained
class NaiveBayes:
    """Multinomial Naive Bayes on TF-IDF of word uni- and bigrams."""

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import make_pipeline
        self.model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                   MultinomialNB(alpha=0.1))

    def fit(self, texts: list[str], labels: list[str]) -> "NaiveBayes":
        self.model.fit(texts, labels)
        return self

    def __call__(self, texts: list[str]) -> list[str]:
        return list(self.model.predict(texts))


_finbert = None


def finbert(texts: list[str], batch_size: int = 64) -> list[str]:
    """ProsusAI/finbert, the model the MLTradingBot repo uses. Unlike the repo we
    classify every headline on its own instead of summing the logits of all
    headlines of three days. Runs on the GPU if PyTorch sees one."""
    global _finbert
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if _finbert is None:
        tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(device).eval()
        _finbert = tok, model
    tok, model = _finbert
    id2label = model.config.id2label
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                        truncation=True, max_length=128).to(device)
            pred = model(**batch).logits.argmax(-1).tolist()
            out += [id2label[p].lower() for p in pred]
    return out


# ---------------------------------------------------------------- LLM
OLLAMA = os.getenv("OLLAMA_HOST", "http://localhost:11434")
SCHEMA = {"type": "object", "properties": {"sentiment": {"type": "string", "enum": LABELS}},
          "required": ["sentiment"]}
SYSTEM = ("You are a financial analyst. Classify the sentiment of a financial news text "
          "from the point of view of an investor in the company it is about: "
          "positive (likely to raise the share price), negative (likely to lower it) "
          "or neutral (no clear effect, or only facts without an opinion). "
          'Answer only with JSON: {"sentiment": "positive" | "neutral" | "negative"}.')


def _messages(text: str, ticker: str | None, examples: list[tuple[str, str]]) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex_text, ex_label in examples:
        msgs += [{"role": "user", "content": ex_text},
                 {"role": "assistant", "content": json.dumps({"sentiment": ex_label})}]
    prefix = f"Stock: {ticker}\n" if ticker else ""
    msgs.append({"role": "user", "content": prefix + text})
    return msgs


SYSTEM_BATCH = ("You are a financial analyst. You get a numbered list of financial news texts. "
                "Classify the sentiment of each text on its own, from the point of view of an "
                "investor in the company it is about (given in brackets, if known): "
                "positive (likely to raise the share price), negative (likely to lower it) "
                "or neutral (no clear effect, or only facts without an opinion). "
                'Answer only with JSON: {"labels": [...]}, exactly one label per text, in the same order.')


def _numbered(texts: list[str], tickers: list[str | None]) -> str:
    return "\n".join(f"{i}. " + (f"[{tk}] " if tk else "") + " ".join(t.split())
                     for i, (t, tk) in enumerate(zip(texts, tickers), 1))


def _batch_messages(texts: list[str], tickers: list[str | None],
                    examples: list[tuple[str, str]]) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_BATCH}]
    if examples:  # few-shot: one solved list as a demonstration, shuffled so the order says nothing
        ex = list(examples)
        random.Random(0).shuffle(ex)
        msgs += [{"role": "user", "content": _numbered([t for t, _ in ex], [None] * len(ex))},
                 {"role": "assistant", "content": json.dumps({"labels": [lab for _, lab in ex]})}]
    msgs.append({"role": "user", "content": _numbered(texts, tickers)})
    return msgs


def llm(texts: list[str], model: str = "qwen3.5:9b", tickers: list[str | None] | None = None,
        examples: list[tuple[str, str]] = (), batch: int = 20) -> list[str]:
    """Ask a local model through Ollama; temperature 0 and a JSON schema, as in the lecture.
    examples=[] is zero-shot, a few (text, label) pairs make it few-shot.

    Ollama works on one request at a time for this model, and each request has a fixed cost,
    so batch=20 puts 20 texts into one request (numbered list -> list of 20 labels).
    batch=1 asks for every text on its own. If a batch answer does not have exactly one valid
    label per text, that batch is asked again text by text. Single answers that do not parse
    count as neutral (the bot then does nothing)."""
    import requests
    tickers = list(tickers) if tickers is not None else [None] * len(texts)
    examples = list(examples)

    def post(messages: list[dict], schema: dict, num_predict: int) -> str:
        r = requests.post(f"{OLLAMA}/api/chat", timeout=600, json={
            "model": model, "messages": messages, "stream": False, "format": schema, "think": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": num_predict}})
        r.raise_for_status()
        return r.json()["message"]["content"]

    def one(text: str, ticker: str | None) -> str:
        try:
            label = json.loads(post(_messages(text, ticker, examples), SCHEMA, 32))["sentiment"]
        except (KeyError, ValueError):
            return "neutral"
        return label if label in LABELS else "neutral"

    def many(ts: list[str], tks: list[str | None]) -> list[str]:
        n = len(ts)
        schema = {"type": "object", "required": ["labels"], "properties": {"labels": {
            "type": "array", "items": {"type": "string", "enum": LABELS}, "minItems": n, "maxItems": n}}}
        try:
            labels = json.loads(post(_batch_messages(ts, tks, examples), schema, 8 * n + 32))["labels"]
            if len(labels) == n and all(lab in LABELS for lab in labels):
                return labels
        except (KeyError, ValueError, TypeError):
            pass
        stats["fallback"] += 1
        return [one(t, tk) for t, tk in zip(ts, tks)]

    stats = {"fallback": 0}
    if batch <= 1:
        return [one(t, tk) for t, tk in zip(texts, tickers)]
    out = []
    for i in range(0, len(texts), batch):
        out += many(texts[i:i + batch], tickers[i:i + batch])
    if stats["fallback"]:
        print(f"    {stats['fallback']} batch(es) had no valid answer and were asked text by text")
    return out


def to_signal(labels: list[str]) -> np.ndarray:
    """positive -> +1 (long), neutral -> 0 (no trade), negative -> -1 (short)."""
    m = {"positive": 1, "neutral": 0, "negative": -1}
    return np.array([m[label] for label in labels])
