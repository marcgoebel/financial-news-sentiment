"""Text preprocessing tuned for financial-news classification."""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Set

logger = logging.getLogger(__name__)

# Generic English stopwords we DROP. Anything sentiment-bearing in finance
# must NOT appear here — see _FINANCE_KEEP for the override list.
_BASIC_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "or", "she", "that", "the",
    "to", "was", "were", "will", "with", "their", "they", "this", "these",
    "those", "we", "you", "your", "i", "me", "my", "but", "if", "while",
    "than", "then", "into", "over", "between", "such", "also",
}

# Words that look like stopwords but carry finance signal — keep them.
_FINANCE_KEEP = {
    "up", "down", "rise", "rises", "rose", "rising", "fall", "falls", "fell",
    "falling", "gain", "gains", "gained", "loss", "losses", "lost", "beat",
    "beats", "missed", "miss", "raised", "cut", "cuts", "high", "low",
    "record", "above", "below", "exceeds", "surge", "surges", "tumble",
    "tumbles", "plunge", "plunges", "soar", "soars", "jump", "jumps",
    "slump", "slumps", "rally", "rallies", "no", "not", "never",
}

_FINAL_STOPWORDS: Set[str] = _BASIC_STOPWORDS - _FINANCE_KEEP


class TextPreprocessor:
    """Clean, tokenize, and normalize news headlines for TF-IDF features."""

    def __init__(self, stopwords: Optional[Set[str]] = None) -> None:
        self.stopwords: Set[str] = stopwords if stopwords is not None else _FINAL_STOPWORDS
        # Try to upgrade to NLTK's English stopwords, minus our finance whitelist.
        try:
            import nltk  # type: ignore
            from nltk.corpus import stopwords as nltk_stopwords  # type: ignore

            try:
                nltk_stopwords.words("english")
            except LookupError:
                nltk.download("stopwords", quiet=True)
            self.stopwords = set(nltk_stopwords.words("english")) - _FINANCE_KEEP
        except Exception as exc:  # noqa: BLE001 — keep working without NLTK
            logger.debug("Using fallback stopwords list (%s)", exc)

    # -- Cleaning ---------------------------------------------------------

    @staticmethod
    def _strip_html(text: str) -> str:
        return re.sub(r"<[^>]+>", " ", text)

    @staticmethod
    def _strip_urls(text: str) -> str:
        return re.sub(r"https?://\S+|www\.\S+", " ", text)

    @staticmethod
    def _strip_special_chars(text: str) -> str:
        # Keep word chars, $ (tickers), %, whitespace, and basic punctuation.
        return re.sub(r"[^\w$%\s\.\-]", " ", text)

    def clean(self, text: str) -> str:
        """Run the full text-cleaning pipeline."""
        if not text:
            return ""
        text = self._strip_html(text)
        text = self._strip_urls(text)
        text = self._strip_special_chars(text)
        text = text.lower()
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # -- Tokenization -----------------------------------------------------

    def tokenize(self, text: str) -> List[str]:
        """Split cleaned text into tokens. Ticker tokens like ``$aapl`` are preserved."""
        try:
            from nltk.tokenize import word_tokenize  # type: ignore
            return word_tokenize(text)
        except Exception:
            return re.findall(r"\$?\w[\w$]*", text)

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Drop stopwords but keep finance-bearing terms (see ``_FINANCE_KEEP``)."""
        return [t for t in tokens if t not in self.stopwords]

    def prepare_for_tfidf(self, text: str) -> str:
        """Full pipeline: clean → tokenize → drop stopwords → re-join."""
        cleaned = self.clean(text)
        tokens = self.tokenize(cleaned)
        kept = self.remove_stopwords(tokens)
        return " ".join(kept)

    def prepare_batch(self, texts: List[str]) -> List[str]:
        """Run :meth:`prepare_for_tfidf` over an iterable of texts."""
        return [self.prepare_for_tfidf(t) for t in texts]
