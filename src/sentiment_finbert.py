"""FinBERT-based sentiment (inference only)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class FinBERTSentiment:
    """Pre-trained FinBERT for finance sentiment — inference only, no training."""

    MODEL_NAME = "finbert"

    def __init__(self, model_name: str = "ProsusAI/finbert") -> None:
        self.model_name = model_name
        self._pipeline = None
        self._available = False
        self._load()

    # -- Loading ----------------------------------------------------------

    def _load(self) -> None:
        """Import transformers + torch lazily; degrade gracefully if missing."""
        try:
            from transformers import pipeline  # type: ignore
            self._pipeline = pipeline(
                "sentiment-analysis",
                model=self.model_name,
                tokenizer=self.model_name,
                truncation=True,
                max_length=512,
            )
            self._available = True
            logger.info("FinBERT loaded: %s", self.model_name)
        except Exception as exc:  # noqa: BLE001 — many failure modes (no torch, offline, etc.)
            logger.warning(
                "FinBERT unavailable (%s) — predictions will return neutral/0.33 placeholders. "
                "Install with: pip install transformers torch",
                exc,
            )
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    # -- Inference --------------------------------------------------------

    @staticmethod
    def _normalize_label(raw_label: str) -> str:
        """Map FinBERT labels (positive/negative/neutral) to our canonical set."""
        label = raw_label.lower().strip()
        if label in {"positive", "negative", "neutral"}:
            return label
        # Some HF models use LABEL_0/1/2 — defensive fallback.
        if label.startswith("label_"):
            idx = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}
            return idx.get(label, "neutral")
        return "neutral"

    def predict(self, text: str) -> Dict[str, Any]:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        if not self._available:
            return [{"label": "neutral", "confidence": 0.33, "model": self.MODEL_NAME}
                    for _ in texts]

        # Transformers pipeline accepts batched input out of the box.
        raw = self._pipeline(list(texts))
        if isinstance(raw, dict):  # single-input edge case
            raw = [raw]

        return [
            {
                "label": self._normalize_label(r["label"]),
                "confidence": float(r["score"]),
                "model": self.MODEL_NAME,
            }
            for r in raw
        ]

    # -- Evaluation (read-only on labelled data) --------------------------

    def evaluate(self, texts: List[str], labels: List[str]) -> Dict[str, Any]:
        from sklearn.metrics import classification_report  # local import

        preds = [p["label"] for p in self.predict_batch(texts)]
        report = classification_report(
            labels, preds, output_dict=True, zero_division=0,
        )
        return {
            "accuracy": float(report["accuracy"]),
            "f1_positive": float(report.get("positive", {}).get("f1-score", 0.0)),
            "f1_negative": float(report.get("negative", {}).get("f1-score", 0.0)),
            "f1_neutral": float(report.get("neutral", {}).get("f1-score", 0.0)),
            "macro_f1": float(report["macro avg"]["f1-score"]),
        }
