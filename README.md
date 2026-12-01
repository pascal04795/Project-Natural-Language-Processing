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

## Setup after cloning

The data is not in git (`data/` is ignored); each of us downloads it once. Period, universe and gold set are fixed in the repo, so we both get the same data.

1. Create the environment (Windows, Python 3.13):
   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
   With an NVIDIA GPU use the CUDA build of PyTorch instead (see requirements.txt).
2. Copy `.env.example` to `.env` and enter the keys of your own free Alpaca account (alpaca.markets, paper trading → API keys). `.env` stays local.
3. Download and prepare the data (about 25 minutes, mostly the news download):
   ```
   .venv\Scripts\python analysis\00_download_phrasebank.py
   .venv\Scripts\python analysis\02_download_prices.py
   .venv\Scripts\python analysis\03_download_news_alpaca.py
   .venv\Scripts\python analysis\04_prepare_events.py
   ```
4. Run the methods and the backtest:
   ```
   .venv\Scripts\python analysis\05_eval_phrasebank.py
   .venv\Scripts\python analysis\06_classify.py
   .venv\Scripts\python analysis\07_backtest.py
   ```

### What the scripts do

| Script | Purpose |
|---|---|
| `00_download_phrasebank.py` | Financial PhraseBank → `data/raw/phrasebank/` |
| `01_universe.py` | Nasdaq-100 list from Wikipedia → `analysis/nasdaq100.csv`. **Already done (12 Nov 2026) and committed; do not rerun**, the index changes over time |
| `02_download_prices.py` | daily prices, Nov 2023 – Nov 2026, plus QQQ and SPY |
| `03_download_news_alpaca.py [--test]` | all headlines; `--test` only checks how far back the history goes; restartable |
| `04_prepare_events.py` | relevance filter (headline names the company) and entry day of every trade |
| `05_eval_phrasebank.py [--llm qwen3.5:9b]` | accuracy of every method on the Financial PhraseBank |
| `06_classify.py [--methods ...]` | labels every headline with each method (cached, resumable); default: the fast methods vader, lm, nb |
| `07_backtest.py` | 3/5/10-day holding periods, baselines, one-day-later robustness check |
| `08_goldset.py score` | agreement on our gold set (Cohen's kappa) and every method against it. The sample in `goldset/` is drawn already: **do not run `make` again** |
| `09_report_assets.py` | figures and LaTeX tables for the report → `report/abbildungen/`, `report/tabellen/` (German number format; `report/` stays local, it is not in git); rerun after any new result |

Settings shared by all scripts (period, horizons, benchmarks) are in `analysis/common.py`. Results land in `results/` (versioned), everything else in `data/` (not versioned).

### Gold set

Each of us fills the column `label` (positive / neutral / negative) in our own file, `goldset/labels_person1.csv` or `goldset/labels_person2.csv`, without looking at the other file or at the model outputs. Question: would an investor in this stock read the headline as good, bad or neither? Then `08_goldset.py score`.

Labelling rules we agreed on:
- Analyst notes ("... Raises/Lowers Price Target to $X"): raised price target = positive, lowered = negative, whatever the rating.
- Always judge from the point of view of the stock in the `ticker` column, even if the headline is mainly about another company.
- Market round-ups, previews, transcripts and "what's going on" headlines without a direction = neutral.

Push your labelled file only after both of us are done, so neither sees the other's labels.

## GPU

FinBERT and the LLM are slow without a GPU. `06_classify.py` and `05_eval_phrasebank.py` use CUDA automatically when PyTorch finds it; the LLM needs a running [Ollama](https://ollama.com) with `ollama pull qwen3.5:9b`. Install the CUDA build of PyTorch as described in requirements.txt. Classification is cached in `data/interim/predictions/`, so a long run can be interrupted and resumed.
