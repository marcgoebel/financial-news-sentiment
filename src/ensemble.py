"""Ensemble: combine multiple sentiment models via weighted majority vote."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

# Tie-breaker hierarchy: FinBERT wins over XGBoost wins over TF-IDF.
# Reflects empirical performance on finance text.
_TIEBREAKER_PRIORITY = ("finbert", "xgboost", "tfidf_logreg")


class SentimentEnsemble:
    """Aggregate predictions from N sentiment models into one decision."""

    def __init__(self, models: Sequence[Any]) -> None:
        if not models:
            raise ValueError("SentimentEnsemble requires at least one model")
        self.models = list(models)

    # -- Inference --------------------------------------------------------

    def predict(self, text: str) -> Dict[str, Any]:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Run all models, then majority-vote per text with FinBERT tiebreaker."""
        # Each entry is a list of N model results for the i-th text.
        per_model_results = [m.predict_batch(texts) for m in self.models]

        out: List[Dict[str, Any]] = []
        for i in range(len(texts)):
            model_votes: Dict[str, Dict[str, Any]] = {}
            for results in per_model_results:
                vote = results[i]
                model_votes[vote["model"]] = {
                    "label": vote["label"],
                    "confidence": vote["confidence"],
                }

            label, agreement, confidence = self._vote(model_votes)
            out.append({
                "ensemble_label": label,
                "ensemble_confidence": confidence,
                "agreement": f"{agreement}/{len(self.models)}",
                "model_votes": model_votes,
            })
        return out

    # -- Voting -----------------------------------------------------------

    @staticmethod
    def _vote(model_votes: Dict[str, Dict[str, Any]]):
        """Return (label, agreement_count, mean_confidence_for_winner)."""
        labels = [v["label"] for v in model_votes.values()]
        counts = Counter(labels)
        top_count = max(counts.values())
        top_labels = [lbl for lbl, c in counts.items() if c == top_count]

        if len(top_labels) == 1:
            winner = top_labels[0]
        else:
            # Tie — pick the label voted by the highest-priority model present.
            winner = None
            for priority_model in _TIEBREAKER_PRIORITY:
                vote = model_votes.get(priority_model)
                if vote and vote["label"] in top_labels:
                    winner = vote["label"]
                    break
            if winner is None:  # final defensive fallback
                winner = max(
                    top_labels,
                    key=lambda lbl: sum(
                        v["confidence"] for v in model_votes.values() if v["label"] == lbl
                    ),
                )

        winning_confs = [v["confidence"] for v in model_votes.values() if v["label"] == winner]
        mean_conf = sum(winning_confs) / len(winning_confs) if winning_confs else 0.0
        return winner, top_count, mean_conf

    # -- Model comparison ------------------------------------------------

    def compare_models(self, texts: List[str], labels: List[str]) -> pd.DataFrame:
        """Build a side-by-side accuracy / F1 comparison table for the constituent models."""
        rows = []
        for model in self.models:
            metrics = model.evaluate(texts, labels)
            rows.append({
                "Model": model.MODEL_NAME,
                "Accuracy": round(metrics["accuracy"], 3),
                "F1 (pos)": round(metrics["f1_positive"], 3),
                "F1 (neg)": round(metrics["f1_negative"], 3),
                "F1 (neu)": round(metrics["f1_neutral"], 3),
                "Macro F1": round(metrics["macro_f1"], 3),
            })

        # Also evaluate the ensemble itself.
        ensemble_preds = [p["ensemble_label"] for p in self.predict_batch(texts)]
        from sklearn.metrics import classification_report  # local import
        report = classification_report(
            labels, ensemble_preds, output_dict=True, zero_division=0,
        )
        rows.append({
            "Model": "ensemble",
            "Accuracy": round(report["accuracy"], 3),
            "F1 (pos)": round(report.get("positive", {}).get("f1-score", 0.0), 3),
            "F1 (neg)": round(report.get("negative", {}).get("f1-score", 0.0), 3),
            "F1 (neu)": round(report.get("neutral", {}).get("f1-score", 0.0), 3),
            "Macro F1": round(report["macro avg"]["f1-score"], 3),
        })

        return pd.DataFrame(rows)
