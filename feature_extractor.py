"""
src/feature_extractor.py
-------------------------
TF-IDF feature extraction for the SMS spam classifier.

Wraps sklearn's TfidfVectorizer with sensible defaults tuned for
short SMS messages and exposes helpers for fitting, transforming,
and persisting the vectorizer.
"""

import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Optional


class SMSTfidfExtractor:
    """
    TF-IDF feature extractor optimised for short SMS messages.

    Key design choices:
        - sublinear_tf=True   : log-scale TF to dampen frequency dominance
        - ngram_range=(1, 2)  : unigrams + bigrams catch phrases like "free entry"
        - max_features=8000   : keeps memory manageable
        - min_df=2            : ignore terms appearing only once (noise)
        - max_df=0.95         : ignore near-universal terms
    """

    DEFAULT_PARAMS = {
        "sublinear_tf": True,
        "ngram_range": (1, 2),
        "max_features": 8000,
        "min_df": 2,
        "max_df": 0.95,
        "analyzer": "word",
        "strip_accents": "unicode",
    }

    def __init__(self, vectorizer_params: Optional[dict] = None):
        params = {**self.DEFAULT_PARAMS, **(vectorizer_params or {})}
        self.vectorizer = TfidfVectorizer(**params)
        self._is_fitted = False

    # ──────────────────────────────────────────
    # Core API
    # ──────────────────────────────────────────

    def fit(self, texts):
        """Fit the vectorizer on a collection of preprocessed texts."""
        self.vectorizer.fit(texts)
        self._is_fitted = True
        print(f"[Extractor] Vocabulary size: {len(self.vectorizer.vocabulary_):,} features")
        return self

    def transform(self, texts):
        """Transform texts to a TF-IDF sparse matrix."""
        if not self._is_fitted:
            raise RuntimeError("Vectorizer must be fitted before transforming.")
        return self.vectorizer.transform(texts)

    def fit_transform(self, texts):
        """Fit and transform in one step."""
        matrix = self.vectorizer.fit_transform(texts)
        self._is_fitted = True
        print(f"[Extractor] Vocabulary size: {len(self.vectorizer.vocabulary_):,} features")
        return matrix

    # ──────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────

    def save(self, path: str):
        """Pickle the fitted vectorizer to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.vectorizer, f)
        print(f"[Extractor] Saved vectorizer → {path}")

    def load(self, path: str):
        """Load a previously pickled vectorizer."""
        with open(path, "rb") as f:
            self.vectorizer = pickle.load(f)
        self._is_fitted = True
        print(f"[Extractor] Loaded vectorizer ← {path}")
        return self

    # ──────────────────────────────────────────
    # Diagnostics
    # ──────────────────────────────────────────

    def top_features(self, n: int = 20):
        """Return the n most common features by IDF score (ascending = most common)."""
        if not self._is_fitted:
            raise RuntimeError("Vectorizer not fitted yet.")
        idf_scores = self.vectorizer.idf_
        feature_names = self.vectorizer.get_feature_names_out()
        indices = np.argsort(idf_scores)[:n]
        return [(feature_names[i], round(idf_scores[i], 4)) for i in indices]

    def spam_signal_features(self, n: int = 20):
        """Return top n features with lowest IDF (appear in most documents – likely spam signals)."""
        return self.top_features(n)

    @property
    def vocab_size(self) -> int:
        if not self._is_fitted:
            return 0
        return len(self.vectorizer.vocabulary_)


# ─────────────────────────────────────────────
# Quick sanity-check
# ─────────────────────────────────────────────
if __name__ == "__main__":
    sample_texts = [
        "free entry prize claim now win",
        "winner selected cash reward call",
        "hey are you coming to the party tonight",
        "can you pick up milk on way home",
        "urgent your account suspended verify now",
        "see you at the gym tomorrow morning",
    ]

    extractor = SMSTfidfExtractor()
    matrix = extractor.fit_transform(sample_texts)
    print(f"Matrix shape: {matrix.shape}")
    print(f"Top features (lowest IDF): {extractor.top_features(10)}")
