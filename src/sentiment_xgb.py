"""Challenger sentiment model: TF-IDF features + XGBoost classifier."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from .preprocessor import TextPreprocessor

logger = logging.getLogger(__name__)


class XGBSentiment:
    """XGBoost classifier over TF-IDF features. Same public interface as TFIDFSentiment."""

    MODEL_NAME = "xgboost"

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        max_depth: int = 6,
        n_estimators: int = 200,
        learning_rate: float = 0.1,
    ) -> None:
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=tuple(ngram_range),
            min_df=2,
            sublinear_tf=True,
        )
        self.label_encoder = LabelEncoder()
        self.classifier = XGBClassifier(
            objective="multi:softprob",
            max_depth=max_depth,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            eval_metric="mlogloss",
            tree_method="hist",
            verbosity=0,
        )
        self._classes: Optional[List[str]] = None

    # -- Train / evaluate -------------------------------------------------

    def train(self, texts: List[str], labels: List[str]) -> None:
        cleaned = self.preprocessor.prepare_batch(texts)
        X = self.vectorizer.fit_transform(cleaned).astype(np.float32)
        y = self.label_encoder.fit_transform(labels)
        self.classifier.fit(X, y)
        self._classes = list(self.label_encoder.classes_)
        logger.info("Trained XGBoost on %d docs, %d features, %d trees",
                    len(texts), X.shape[1], self.classifier.n_estimators)

    def evaluate(self, texts: List[str], labels: List[str]) -> Dict[str, Any]:
        cleaned = self.preprocessor.prepare_batch(texts)
        X = self.vectorizer.transform(cleaned).astype(np.float32)
        y_true = self.label_encoder.transform(labels)
        y_pred = self.classifier.predict(X)
        pred_labels = self.label_encoder.inverse_transform(y_pred)
        true_labels = self.label_encoder.inverse_transform(y_true)
        report = classification_report(
            true_labels, pred_labels, output_dict=True, zero_division=0,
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
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        if self._classes is None:
            return [{"label": "neutral", "confidence": 0.33, "model": self.MODEL_NAME}
                    for _ in texts]

        cleaned = self.preprocessor.prepare_batch(texts)
        X = self.vectorizer.transform(cleaned).astype(np.float32)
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

    # -- Feature importance ----------------------------------------------

    def get_feature_importance(self, top_n: int = 20) -> List[Tuple[str, float]]:
        """Return the top-``top_n`` n-grams ranked by XGBoost importance."""
        if self._classes is None:
            return []
        importances = self.classifier.feature_importances_
        feature_names = self.vectorizer.get_feature_names_out()
        ranked = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        return [(name, float(score)) for name, score in ranked[:top_n] if score > 0]

    # -- Serialization ---------------------------------------------------

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"vectorizer": self.vectorizer,
             "classifier": self.classifier,
             "label_encoder": self.label_encoder,
             "classes": self._classes},
            path,
        )
        logger.info("Saved XGBoost model to %s", path)

    def load(self, path: str | Path) -> None:
        bundle = joblib.load(path)
        self.vectorizer = bundle["vectorizer"]
        self.classifier = bundle["classifier"]
        self.label_encoder = bundle["label_encoder"]
        self._classes = bundle["classes"]
        logger.info("Loaded XGBoost model from %s", path)
