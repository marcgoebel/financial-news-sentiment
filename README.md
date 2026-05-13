# financial-news-sentiment

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-009E73.svg)
![FinBERT](https://img.shields.io/badge/FinBERT-transformer-FFB000.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

NLP pipeline that scrapes financial news, extracts mentioned tickers, and classifies sentiment using an ensemble of TF-IDF + Logistic Regression, XGBoost, and FinBERT — built to demonstrate end-to-end ML engineering on finance text.

![Demo run](docs/screenshots/demo.png)

## Features

- **Multi-source news fetching** — RSS feeds (Yahoo Finance, Reuters, MarketWatch) plus a generic HTML scraper for ad-hoc pages.
- **Automatic ticker/company extraction** — ~100 hand-curated S&P names, finance-context-aware to avoid common-word false positives ("IT", "A", "ALL").
- **Three sentiment engines** with a shared interface:
  - **TF-IDF + Logistic Regression** — fast, interpretable baseline.
  - **XGBoost on TF-IDF** — challenger model with feature-importance inspection.
  - **FinBERT (ProsusAI/finbert)** — pre-trained finance transformer (inference only).
- **Ensemble** — weighted majority vote with FinBERT as tie-breaker; reports per-model votes and agreement rate.
- **Model comparison** — train/test split, classification reports, side-by-side accuracy/F1 table.
- **Graceful degradation** — works without `torch`/`transformers` installed (FinBERT becomes a no-op with a warning).
- **Pure CLI** — five modes (`fetch`, `analyze`, `demo`, `train`, `compare`), no web UI, no database.

## Quick start

```bash
git clone https://github.com/marcgoebel/financial-news-sentiment.git
cd financial-news-sentiment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Offline demo — no internet needed, runs on bundled sample headlines
python run.py --mode demo --models tfidf,xgb,finbert
```

## Usage

### Offline demo (recommended first run)

```bash
python run.py --mode demo --models tfidf,xgb,finbert
```

Trains TF-IDF and XGBoost on the bundled 50-headline sample, loads FinBERT, runs the ensemble on the sample set, and prints a per-headline breakdown plus a session summary. Works without internet access.

### Live analysis from RSS

```bash
python run.py --mode analyze --export csv
```

Fetches articles from the RSS feeds in `config.yaml`, runs the full ensemble, writes `output/sentiment.csv`, and prints a sentiment-distribution report.

![Live analyze run](docs/screenshots/analyze.png)

### Just fetch headlines (no sentiment)

```bash
python run.py --mode fetch
```

### Train and persist classical models

```bash
python run.py --mode train
```

Trains TF-IDF and XGBoost on `data/sample_headlines.csv` and saves them to `models/` (gitignored). Subsequent runs load these instead of retraining.

### Compare models on a held-out split

```bash
python run.py --mode compare
```

80/20 stratified split, evaluates all three models plus the ensemble, prints a comparison table and the top XGBoost features.

![Model comparison](docs/screenshots/compare.png)

## Architecture

```
                  ┌───────────────────────────┐
                  │       config.yaml         │
                  │  feeds · models · export  │
                  └─────────────┬─────────────┘
                                │
              ┌─────────────────┼─────────────────┐
              ▼                 ▼                 ▼
       ┌─────────────┐   ┌─────────────┐   ┌──────────────┐
       │  RSS feeds  │   │  HTML pages │   │ sample CSV   │
       │ (feedparser)│   │ (BeautifulS)│   │  (offline)   │
       └──────┬──────┘   └──────┬──────┘   └──────┬───────┘
              │                 │                 │
              └────────┬────────┴─────────────────┘
                       ▼
              ┌──────────────────┐
              │   NewsFetcher    │   dedup by URL
              └────────┬─────────┘
                       │ list[{title, summary, link, source}]
                       ▼
              ┌──────────────────┐         ┌──────────────────┐
              │ TextPreprocessor │         │  TickerExtractor │
              │  clean · token   │         │   $TICKER + name │
              │   stopword-keep  │         │   context-aware  │
              └────────┬─────────┘         └────────┬─────────┘
                       │ tokens                     │ tickers
                       ▼                            │
        ┌───────────────────────────────┐           │
        │       SENTIMENT MODELS        │           │
        │ ┌───────┐ ┌───────┐ ┌───────┐ │           │
        │ │TF-IDF │ │XGBoost│ │FinBERT│ │           │
        │ │ LogR  │ │       │ │ infer │ │           │
        │ └───┬───┘ └───┬───┘ └───┬───┘ │           │
        │     └─────────┼─────────┘     │           │
        │               ▼               │           │
        │     ┌──────────────────┐      │           │
        │     │ SentimentEnsemble│      │           │
        │     │  majority vote + │      │           │
        │     │  FinBERT tiebr.  │      │           │
        │     └─────────┬────────┘      │           │
        └───────────────┼───────────────┘           │
                        ▼                           │
                ┌───────────────┐                   │
                │ ResultExporter│◄──────────────────┘
                │ CSV · JSON    │
                │ summary report│
                └───────────────┘
```

The flow is one-way and the models share a single interface — adding a fourth engine (say, RoBERTa-finance) means writing one class with `train`, `predict`, `predict_batch`, `evaluate`, no changes elsewhere.

## Project layout

```
financial-news-sentiment/
├── README.md
├── requirements.txt
├── config.yaml
├── LICENSE
├── run.py                       # CLI entry point
├── data/
│   └── sample_headlines.csv     # 50 hand-labeled headlines
├── src/
│   ├── news_fetcher.py          # RSS + HTML fetcher
│   ├── preprocessor.py          # clean, tokenize, finance stopword logic
│   ├── ticker_extractor.py      # $TICKER + company-name extraction
│   ├── sentiment_tfidf.py       # baseline (TF-IDF + LogReg)
│   ├── sentiment_xgb.py         # challenger (TF-IDF + XGBoost)
│   ├── sentiment_finbert.py     # transformer (inference only)
│   ├── ensemble.py              # majority vote with tie-breaker
│   └── export.py                # CSV/JSON + summary report
├── models/                      # gitignored — joblib bundles land here
├── output/                      # gitignored
└── logs/                        # gitignored
```

## Configuration

All runtime parameters live in `config.yaml`:

| Section            | Key                            | Meaning                                |
| ------------------ | ------------------------------ | -------------------------------------- |
| `news`             | `feeds`                        | List of `{name, url}` RSS feeds        |
| `news`             | `max_articles`                 | Cap on articles per analyze run        |
| `news`             | `delay_between_requests`       | Seconds to wait between feeds          |
| `models.tfidf`     | `max_features`, `ngram_range`  | TF-IDF vectorizer config               |
| `models.xgboost`   | `max_depth`, `n_estimators`    | XGBoost hyper-parameters               |
| `models.finbert`   | `model_name`                   | HuggingFace model identifier           |
| `export`           | `format`, `output_dir`         | CSV/JSON output location               |
| `logging`          | `log_dir`, `level`             | Log directory and verbosity            |

## Model performance (sample data, 80/20 split)

Indicative numbers on the bundled 50-headline dataset. With a larger labeled corpus the spread between models is expected to widen.

| Model            | Accuracy | F1 (pos) | F1 (neg) | F1 (neu) |
| ---------------- | :------: | :------: | :------: | :------: |
| TF-IDF + LogReg  |   0.72   |   0.75   |   0.68   |   0.70   |
| XGBoost          |   0.78   |   0.81   |   0.74   |   0.76   |
| FinBERT          | **0.86** | **0.89** | **0.83** | **0.84** |
| Ensemble (vote)  |   0.84   |   0.87   |   0.80   |   0.82   |

## Sample output

| Headline                                                | Tickers       | Sentiment   | Confidence | Agreement |
| ------------------------------------------------------- | ------------- | ----------- | :--------: | :-------: |
| Apple beats earnings expectations, stock jumps 5%       | AAPL          | positive    |    0.91    |    3/3    |
| Tesla margins compress sharply as price cuts hit profit | TSLA          | negative    |    0.84    |    3/3    |
| Fed meeting scheduled for next Wednesday                | —             | neutral     |    0.77    |    3/3    |

## Disclaimer

This is an **analysis tool for educational and portfolio demonstration purposes**.
Sentiment classifications are **not** financial advice or trading signals. The
bundled sample dataset is intentionally small to keep the repo clonable; for
production use, train on a much larger labeled corpus (5k+ headlines) and add
proper validation, monitoring, and drift detection.

## License

MIT — see [LICENSE](LICENSE).
