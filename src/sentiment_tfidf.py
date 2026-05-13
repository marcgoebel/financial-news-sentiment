"""Baseline sentiment model: TF-IDF features + Logistic Regression."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from .preprocessor import TextPreprocessor

logger = logging.getLogger(__name__)

_LABELS = ("negative", "neutral", "positive")


class TFIDFSentiment:
    """Logistic-regression sentiment classifier over TF-IDF n-gram features."""

    MODEL_NAME = "tfidf_logreg"

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 2,
    ) -> None:
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=tuple(ngram_range),
            min_df=min_df,
            sublinear_tf=True,
        )
        # multi-class via LogReg with L2 penalty; balanced class weights help on
        # our slightly skewed sample dataset.
        self.classifier = LogisticRegression(
            max_iter=1000, class_weight="balanced", C=1.0,
        )
        self._classes: Optional[List[str]] = None

    # -- Train / evaluate -------------------------------------------------

    def train(self, texts: List[str], labels: List[str]) -> None:
        """Fit the TF-IDF vectorizer and the logistic-regression head."""
        cleaned = self.preprocessor.prepare_batch(texts)
        X = self.vectorizer.fit_transform(cleaned)
        self.classifier.fit(X, labels)
        self._classes = list(self.classifier.classes_)
        logger.info("Trained TF-IDF on %d docs, %d features",
                    len(texts), X.shape[1])

    def evaluate(self, texts: List[str], labels: List[str]) -> Dict[str, Any]:
        """Return per-class precision / recall / F1 and overall accuracy."""
        cleaned = self.preprocessor.prepare_batch(texts)
        X = self.vectorizer.transform(cleaned)
        preds = self.classifier.predict(X)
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

    # -- Inference --------------------------------------------------------

    def predict(self, text: str) -> Dict[str, Any]:
        """Predict label + confidence for a single text."""
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Vectorized prediction over a list of texts."""
        if self._classes is None:
            # Pre-train fallback: neutral with very low confidence so the
            # ensemble can still operate without crashing.
            return [{"label": "neutral", "confidence": 0.33, "model": self.MODEL_NAME}
                    for _ in texts]

        cleaned = self.preprocessor.prepare_batch(texts)
        X = self.vectorizer.transform(cleaned)
        probs = self.classifier.predict_proba(X)
        results: List[Dict[str, Any]] = []
        for row in probs:
            top_idx = int(np.argmax(row))
            results.append({
                "label": self._classes[top_idx],
                "confidence": float(row[top_idx]),
                "model": self.MODEL_NAME,
            })
        return results

    # -- Serialization ----------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist vectorizer + classifier to a single joblib bundle."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"vectorizer": self.vectorizer,
             "classifier": self.classifier,
             "classes": self._classes},
            path,
        )
        logger.info("Saved TF-IDF model to %s", path)

    def load(self, path: str | Path) -> None:
        """Restore vectorizer + classifier from a joblib bundle."""
        bundle = joblib.load(path)
        self.vectorizer = bundle["vectorizer"]
        self.classifier = bundle["classifier"]
        self._classes = bundle["classes"]
        logger.info("Loaded TF-IDF model from %s", path)
