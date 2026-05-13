"""Export sentiment results to CSV/JSON and build a printable summary report."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


class ResultExporter:
    """Persist analysis output and produce a readable summary report."""

    def __init__(self, output_dir: str = "output") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # -- Writers ----------------------------------------------------------

    def to_csv(self, results: List[Dict[str, Any]], filename: str = "sentiment.csv") -> Path:
        """Flatten records and write to a UTF-8 CSV file."""
        path = self.output_dir / filename
        df = self._to_dataframe(results)
        df.to_csv(path, index=False, encoding="utf-8")
        logger.info("Wrote %d rows to %s", len(df), path)
        return path

    def to_json(self, results: List[Dict[str, Any]], filename: str = "sentiment.json") -> Path:
        """Write the full nested result list to a pretty-printed JSON file."""
        path = self.output_dir / filename
        with path.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2, default=str)
        logger.info("Wrote %d records to %s", len(results), path)
        return path

    @staticmethod
    def _to_dataframe(results: List[Dict[str, Any]]) -> pd.DataFrame:
        rows = []
        for r in results:
            tickers = ",".join(t["ticker"] for t in (r.get("tickers") or []))
            rows.append({
                "headline": r.get("headline"),
                "tickers": tickers,
                "sentiment": r.get("ensemble_label"),
                "confidence": round(float(r.get("ensemble_confidence", 0.0)), 3),
                "agreement": r.get("agreement"),
                "tfidf_logreg": r.get("model_votes", {}).get("tfidf_logreg", {}).get("label"),
                "xgboost": r.get("model_votes", {}).get("xgboost", {}).get("label"),
                "finbert": r.get("model_votes", {}).get("finbert", {}).get("label"),
                "source": r.get("source"),
                "url": r.get("url"),
                "analyzed_at": r.get("analyzed_at"),
            })
        return pd.DataFrame(rows)

    # -- Reporting -------------------------------------------------------

    def summary_report(self, results: List[Dict[str, Any]]) -> str:
        """Build, print, and return a multi-section text summary."""
        if not results:
            text = "=== Summary ===\n  No headlines analyzed.\n"
            print(text)
            return text

        total = len(results)
        sentiments = Counter(r.get("ensemble_label") for r in results)
        tickers_flat = [t["ticker"] for r in results for t in (r.get("tickers") or [])]
        top_tickers = Counter(tickers_flat).most_common(5)

        agreement_counts = Counter(r.get("agreement") for r in results)
        full_agreement = agreement_counts.get(
            f"{len(next(iter(results)).get('model_votes', {}))}/" \
            f"{len(next(iter(results)).get('model_votes', {}))}",
            0,
        )
        agreement_rate = (full_agreement / total) * 100 if total else 0.0

        avg_conf_by_model: Dict[str, List[float]] = {}
        for r in results:
            for model_name, vote in (r.get("model_votes") or {}).items():
                avg_conf_by_model.setdefault(model_name, []).append(vote["confidence"])

        most_pos = max(
            results, key=lambda r: (
                r.get("ensemble_label") == "positive",
                float(r.get("ensemble_confidence") or 0.0),
            ),
        )
        most_neg = max(
            results, key=lambda r: (
                r.get("ensemble_label") == "negative",
                float(r.get("ensemble_confidence") or 0.0),
            ),
        )

        lines: List[str] = ["=== Analysis Summary ==="]
        lines.append(f"  Total articles            {total:>10}")
        lines.append(f"  Full model agreement     {agreement_rate:>9.1f}%")
        lines.append("")
        lines.append("=== Sentiment distribution ===")
        for label in ("positive", "negative", "neutral"):
            count = sentiments.get(label, 0)
            pct = (count / total) * 100 if total else 0.0
            lines.append(f"  {label:<24} {count:>5} ({pct:>5.1f}%)")
        if avg_conf_by_model:
            lines.append("")
            lines.append("=== Avg confidence by model ===")
            for model_name, confs in avg_conf_by_model.items():
                avg = sum(confs) / len(confs)
                lines.append(f"  {model_name:<24} {avg:>10.3f}")
        if top_tickers:
            lines.append("")
            lines.append("=== Top tickers mentioned ===")
            for ticker, count in top_tickers:
                lines.append(f"  {ticker:<24} {count:>10}")
        lines.append("")
        lines.append("=== Highlights ===")
        lines.append(f"  most positive:  {(most_pos.get('headline') or '')[:70]}")
        lines.append(f"  most negative:  {(most_neg.get('headline') or '')[:70]}")

        text = "\n".join(lines)
        print("\n" + text + "\n")
        return text
