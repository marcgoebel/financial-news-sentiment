"""CLI entry point for the financial-news sentiment analyzer."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.ensemble import SentimentEnsemble
from src.export import ResultExporter
from src.news_fetcher import NewsFetcher
from src.sentiment_finbert import FinBERTSentiment
from src.sentiment_tfidf import TFIDFSentiment
from src.sentiment_xgb import XGBSentiment
from src.ticker_extractor import TickerExtractor

_SAMPLE_PATH = Path("data/sample_headlines.csv")
_MODEL_DIR = Path("models")


def _load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _setup_logging(level_name: str, log_dir: str) -> None:
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path / "sentiment.log", encoding="utf-8"),
        ],
    )


# ---- Model factory ---------------------------------------------------------

def _build_models(model_names: List[str], config: Dict[str, Any]):
    models = []
    cfg = config.get("models", {})
    if "tfidf" in model_names:
        m = TFIDFSentiment(
            max_features=int(cfg.get("tfidf", {}).get("max_features", 5000)),
            ngram_range=tuple(cfg.get("tfidf", {}).get("ngram_range", (1, 2))),
            min_df=int(cfg.get("tfidf", {}).get("min_df", 2)),
        )
        bundle_path = _MODEL_DIR / "tfidf.joblib"
        if bundle_path.exists():
            m.load(bundle_path)
        else:
            _train_on_sample(m)
        models.append(m)

    if "xgb" in model_names or "xgboost" in model_names:
        m = XGBSentiment(
            max_depth=int(cfg.get("xgboost", {}).get("max_depth", 6)),
            n_estimators=int(cfg.get("xgboost", {}).get("n_estimators", 200)),
            learning_rate=float(cfg.get("xgboost", {}).get("learning_rate", 0.1)),
        )
        bundle_path = _MODEL_DIR / "xgb.joblib"
        if bundle_path.exists():
            m.load(bundle_path)
        else:
            _train_on_sample(m)
        models.append(m)

    if "finbert" in model_names:
        models.append(FinBERTSentiment(
            model_name=cfg.get("finbert", {}).get("model_name", "ProsusAI/finbert"),
        ))

    if not models:
        raise SystemExit(f"No models selected. Got --models={model_names}")
    return models


def _train_on_sample(model) -> None:
    """Train a classical model on the bundled sample data so demo works out-of-the-box."""
    log = logging.getLogger("run")
    if not _SAMPLE_PATH.exists():
        log.warning("No sample data at %s — model stays untrained", _SAMPLE_PATH)
        return
    df = pd.read_csv(_SAMPLE_PATH)
    log.info("Training %s on %d sample headlines", model.MODEL_NAME, len(df))
    model.train(df["headline"].tolist(), df["label"].tolist())


# ---- Modes -----------------------------------------------------------------

def _mode_fetch(config: Dict[str, Any]) -> int:
    log = logging.getLogger("run")
    fetcher = NewsFetcher(config)
    articles = fetcher.fetch_multiple_feeds()
    log.info("Fetched %d unique articles total", len(articles))
    for art in articles[:10]:
        print(f"  [{art['source']}] {art['title']}")
    if len(articles) > 10:
        print(f"  ... and {len(articles) - 10} more")
    return 0


def _annotate_results(
    headlines: List[str],
    ensemble_preds: List[Dict[str, Any]],
    ticker_extractor: TickerExtractor,
    sources: List[str] | None = None,
    urls: List[str | None] | None = None,
) -> List[Dict[str, Any]]:
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out: List[Dict[str, Any]] = []
    for i, headline in enumerate(headlines):
        pred = ensemble_preds[i]
        out.append({
            "headline": headline,
            "tickers": ticker_extractor.extract(headline),
            "ensemble_label": pred["ensemble_label"],
            "ensemble_confidence": pred["ensemble_confidence"],
            "agreement": pred["agreement"],
            "model_votes": pred["model_votes"],
            "source": sources[i] if sources else None,
            "url": urls[i] if urls else None,
            "analyzed_at": now_iso,
        })
    return out


def _mode_analyze(config: Dict[str, Any], model_names: List[str], export_fmt: str) -> int:
    log = logging.getLogger("run")
    fetcher = NewsFetcher(config)
    articles = fetcher.fetch_multiple_feeds()
    if not articles:
        log.error("No articles fetched — aborting.")
        return 1

    headlines = [a["title"] for a in articles]
    sources = [a["source"] for a in articles]
    urls = [a.get("link") for a in articles]

    models = _build_models(model_names, config)
    ensemble = SentimentEnsemble(models)
    log.info("Running ensemble on %d articles using %s",
             len(headlines), ",".join(m.MODEL_NAME for m in models))
    preds = ensemble.predict_batch(headlines)

    extractor = TickerExtractor()
    results = _annotate_results(headlines, preds, extractor, sources, urls)

    exporter = ResultExporter(output_dir=config.get("export", {}).get("output_dir", "output"))
    if export_fmt in ("csv", "both"):
        exporter.to_csv(results)
    if export_fmt in ("json", "both"):
        exporter.to_json(results)
    exporter.summary_report(results)
    return 0


def _mode_demo(config: Dict[str, Any], model_names: List[str]) -> int:
    log = logging.getLogger("run")
    if not _SAMPLE_PATH.exists():
        log.error("Sample data missing at %s", _SAMPLE_PATH)
        return 2
    df = pd.read_csv(_SAMPLE_PATH)
    headlines = df["headline"].tolist()

    models = _build_models(model_names, config)
    ensemble = SentimentEnsemble(models)
    extractor = TickerExtractor()

    log.info("Analyzing %d sample headlines with %s",
             len(headlines), ",".join(m.MODEL_NAME for m in models))
    preds = ensemble.predict_batch(headlines)

    # Print the first few in detail, then a count for the rest.
    detail_count = min(6, len(headlines))
    for i in range(detail_count):
        pred = preds[i]
        tickers = ", ".join(t["ticker"] for t in extractor.extract(headlines[i])) or "—"
        print(
            f"  [{i + 1:>2}] {pred['ensemble_label']:<8} "
            f"conf={pred['ensemble_confidence']:.2f} "
            f"agree={pred['agreement']} | {tickers:<14} | {headlines[i][:80]}"
        )
    if len(headlines) > detail_count:
        print(f"  ... processing {len(headlines) - detail_count} more headlines")

    results = _annotate_results(headlines, preds, extractor)
    ResultExporter(output_dir=config.get("export", {}).get("output_dir", "output")) \
        .summary_report(results)
    return 0


def _mode_train(config: Dict[str, Any]) -> int:
    log = logging.getLogger("run")
    if not _SAMPLE_PATH.exists():
        log.error("Sample data missing at %s", _SAMPLE_PATH)
        return 2
    df = pd.read_csv(_SAMPLE_PATH)
    X = df["headline"].tolist()
    y = df["label"].tolist()

    _MODEL_DIR.mkdir(exist_ok=True)
    for cls, fname in ((TFIDFSentiment, "tfidf.joblib"), (XGBSentiment, "xgb.joblib")):
        model = cls()
        model.train(X, y)
        model.save(_MODEL_DIR / fname)
    log.info("Models persisted under %s/", _MODEL_DIR)
    return 0


def _mode_compare(config: Dict[str, Any], model_names: List[str]) -> int:
    log = logging.getLogger("run")
    if not _SAMPLE_PATH.exists():
        log.error("Sample data missing at %s", _SAMPLE_PATH)
        return 2
    df = pd.read_csv(_SAMPLE_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df["headline"].tolist(), df["label"].tolist(),
        test_size=0.2, random_state=42, stratify=df["label"],
    )

    models = []
    if "tfidf" in model_names:
        m = TFIDFSentiment()
        m.train(X_train, y_train)
        models.append(m)
    if "xgb" in model_names or "xgboost" in model_names:
        m = XGBSentiment()
        m.train(X_train, y_train)
        models.append(m)
    if "finbert" in model_names:
        models.append(FinBERTSentiment())

    ensemble = SentimentEnsemble(models)
    table = ensemble.compare_models(X_test, y_test)
    print("\n=== Model comparison (held-out 20%) ===")
    print(table.to_string(index=False))

    xgb_model = next((m for m in models if isinstance(m, XGBSentiment)), None)
    if xgb_model is not None:
        print("\n=== XGBoost top features ===")
        for name, score in xgb_model.get_feature_importance(top_n=10):
            print(f"  {name:<24} {score:>10.4f}")
    print()
    log.info("Compare run finished.")
    return 0


# ---- Main ------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Financial news sentiment analyzer")
    parser.add_argument(
        "--mode", required=True,
        choices=("fetch", "analyze", "train", "compare", "demo"),
        help="What to do.",
    )
    parser.add_argument(
        "--models", default="tfidf,xgb,finbert",
        help="Comma-separated subset of {tfidf, xgb, finbert}.",
    )
    parser.add_argument("--export", choices=("csv", "json", "both"), default="csv")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    try:
        config = _load_config(config_path)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    log_cfg = config.get("logging", {})
    _setup_logging(log_cfg.get("level", "INFO"), log_cfg.get("log_dir", "logs"))

    model_names = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    if args.mode == "fetch":
        return _mode_fetch(config)
    if args.mode == "analyze":
        return _mode_analyze(config, model_names, args.export)
    if args.mode == "demo":
        return _mode_demo(config, model_names)
    if args.mode == "train":
        return _mode_train(config)
    if args.mode == "compare":
        return _mode_compare(config, model_names)
    return 2


if __name__ == "__main__":
    sys.exit(main())
