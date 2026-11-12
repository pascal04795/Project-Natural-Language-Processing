# Trading on news sentiment

NLP project, WDS124 (Dr. Oliver R. Sampson, DHBW). Paper due 9 Dec 2026, presentations 17/18 Dec 2026.

## Research question

Can the sentiment of financial news headlines drive a profitable trading strategy, and does a more advanced sentiment method earn more?

- How accurately do a lexicon, a trained model and an LLM classify the sentiment of financial news?
- Does higher classification accuracy lead to higher trading returns?
- How does the result change with the holding period (3, 5 and 10 trading days)?

Positive headline → long, neutral → no trade, negative → short.

Feedback from Sampson on the idea: "I think I understand the idea, and it's very measurable. It would be interesting to see what effect the time horizon of information has on a position. Also interesting would be to see the difference between meme and non-meme stocks, that kind of thing."

## Data

| Role | Source | Content |
|---|---|---|
| Text | Alpaca News API (Benzinga) | 109,549 articles on the current Nasdaq-100 stocks, Nov 2023 – Nov 2026, with publication time; 84,301 headlines name their company |
| Structured | Yahoo Finance via yfinance | Daily prices of the 101 stocks plus QQQ and SPY as benchmarks |
| Validation | Financial PhraseBank (Malo et al. 2014) | 4,846 sentences labelled by finance experts |
| Validation | Own gold set | 100 headlines labelled by both of us independently |

Join: ticker and the first market open after publication.

## Methods

| Kind | Methods |
|---|---|
| Lexicon | VADER, Loughran-McDonald word lists |
| Trained model | Naive Bayes on TF-IDF (trained by us on PhraseBank), FinBERT (`ProsusAI/finbert`) |
| LLM | `qwen3.5:9b` through Ollama, zero-shot and few-shot |

We build on [MLTradingBot](https://github.com/nicknochnack/MLTradingBot) by Nick Renotte (MIT licence): Alpaca news, FinBERT, the long/short idea. Its Lumibot backtest is replaced by our own, because it cannot hold every trade for a fixed period and because all methods must get identical trades. A local copy of the repo is kept in `MLTradingBot-main/` for reference and is not versioned.

## How to run (notebook)

1. `python -m venv .venv`, install PyTorch for the machine and `pip install -r requirements.txt` (see the comments in requirements.txt).
2. Copy `.env.example` to `.env` and enter the keys of a free Alpaca paper-trading account.
3. Scripts in `analysis/`, in this order (`.venv/Scripts/python analysis/<script>`):
   - `01_universe.py` – Nasdaq-100 tickers and company names → `analysis/nasdaq100.csv`
   - `02_download_prices.py` – daily prices, Nov 2023 – Nov 2026, plus QQQ and SPY
   - `03_download_news_alpaca.py [--test]` – all headlines; `--test` only checks how far back the history goes
   - `04_prepare_events.py` – relevance filter (headline names the company) and entry day of every trade
   - `05_eval_phrasebank.py [--llm qwen3.5:9b]` – accuracy of every method on the Financial PhraseBank
   - `06_classify.py [--methods ...]` – labels every headline with each method (cached, resumable)
   - `07_backtest.py` – 3/5/10-day holding periods, baselines, one-day-later robustness check
   - `08_goldset.py make|score` – own gold set and Cohen's kappa
4. Data lands in `data/` (not versioned), results in `results/`.

## GPU

FinBERT and the LLM are slow without a GPU. `06_classify.py` and `05_eval_phrasebank.py` use CUDA automatically when PyTorch finds it; the LLM needs a running [Ollama](https://ollama.com) with `ollama pull qwen3.5:9b`. Install the CUDA build of PyTorch as described in requirements.txt. Classification is cached in `data/interim/predictions/`, so a long run can be interrupted and resumed.
