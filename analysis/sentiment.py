"""The sentiment classifiers we compare. Every one maps a list of texts to labels
"positive", "neutral" or "negative", so they can drive the same trading rule.

    lexicon : vader, loughran_mcdonald
    trained : NaiveBayes (TF-IDF, trained by us), finbert (pretrained, from the MLTradingBot repo)
    LLM     : llm (local model through Ollama, zero-shot or few-shot)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os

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


def llm(texts: list[str], model: str = "qwen3.5:9b", tickers: list[str | None] | None = None,
        examples: list[tuple[str, str]] = (), workers: int = 4) -> list[str]:
    """Ask a local model through Ollama; temperature 0 and a JSON schema, as in the lecture.
    examples=[] is zero-shot, a few (text, label) pairs make it few-shot.
    Answers that do not parse count as neutral (the bot then does nothing)."""
    import requests
    tickers = tickers or [None] * len(texts)

    def one(args: tuple[str, str | None]) -> str:
        text, ticker = args
        r = requests.post(f"{OLLAMA}/api/chat", timeout=300, json={
            "model": model, "messages": _messages(text, ticker, list(examples)), "stream": False,
            "format": SCHEMA, "think": False, "options": {"temperature": 0}})
        r.raise_for_status()
        try:
            label = json.loads(r.json()["message"]["content"])["sentiment"]
        except (KeyError, ValueError):
            return "neutral"
        return label if label in LABELS else "neutral"

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, zip(texts, tickers)))


def to_signal(labels: list[str]) -> np.ndarray:
    """positive -> +1 (long), neutral -> 0 (no trade), negative -> -1 (short)."""
    m = {"positive": 1, "neutral": 0, "negative": -1}
    return np.array([m[label] for label in labels])
