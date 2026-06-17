"""
src/predictor.py
----------------
Inference module for the trained SMS spam classifier.

Loads the saved vectorizer and model, then exposes:
    - predict(text)         → "spam" | "ham"
    - predict_proba(text)   → {"ham": float, "spam": float}
    - predict_batch(texts)  → list of predictions
"""

import os
import json
import pickle
import sys
from typing import Dict, List, Union

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.preprocessor import preprocess_text


# ─────────────────────────────────────────────
# Default paths (relative to project root)
# ─────────────────────────────────────────────
DEFAULT_VECTORIZER_PATH = os.path.join("models", "tfidf_vectorizer.pkl")
DEFAULT_MODEL_PATH      = os.path.join("models", "spam_classifier.pkl")
DEFAULT_META_PATH       = os.path.join("models", "model_meta.json")


class SpamPredictor:
    """
    End-to-end predictor that wraps preprocessing + TF-IDF + classifier.

    Usage:
        predictor = SpamPredictor()
        result = predictor.predict("Win a FREE iPhone now! Click here!")
        # → {"label": "spam", "confidence": 0.987, "probabilities": {...}}
    """

    def __init__(
        self,
        vectorizer_path: str = DEFAULT_VECTORIZER_PATH,
        model_path: str = DEFAULT_MODEL_PATH,
        meta_path: str = DEFAULT_META_PATH,
    ):
        self.vectorizer = self._load_pickle(vectorizer_path)
        self.model      = self._load_pickle(model_path)
        self.meta       = self._load_meta(meta_path)
        self.label_map  = {0: "ham", 1: "spam"}

    # ──────────────────────────────────────────
    # Loading helpers
    # ──────────────────────────────────────────

    @staticmethod
    def _load_pickle(path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model file not found: {path}\n"
                "Run `python train_pipeline.py` first to generate model artefacts."
            )
        with open(path, "rb") as f:
            return pickle.load(f)

    @staticmethod
    def _load_meta(path: str) -> Dict:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return {}

    # ──────────────────────────────────────────
    # Prediction API
    # ──────────────────────────────────────────

    def _process(self, text: str):
        """Preprocess and vectorize a single text."""
        cleaned = preprocess_text(text)
        return self.vectorizer.transform([cleaned])

    def predict(self, text: str) -> Dict[str, Union[str, float, Dict]]:
        """
        Classify a single SMS message.

        Returns:
            {
                "label":         "spam" | "ham",
                "confidence":    float (probability of predicted class),
                "probabilities": {"ham": float, "spam": float},
                "cleaned_text":  str
            }
        """
        cleaned = preprocess_text(text)
        X = self.vectorizer.transform([cleaned])

        label_idx = int(self.model.predict(X)[0])
        label = self.label_map[label_idx]

        try:
            proba = self.model.predict_proba(X)[0]
            probabilities = {
                "ham":  round(float(proba[0]), 4),
                "spam": round(float(proba[1]), 4),
            }
            confidence = round(float(proba[label_idx]), 4)
        except AttributeError:
            probabilities = {"ham": None, "spam": None}
            confidence = None

        return {
            "label":         label,
            "confidence":    confidence,
            "probabilities": probabilities,
            "cleaned_text":  cleaned,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Classify a list of SMS messages."""
        return [self.predict(t) for t in texts]

    def is_spam(self, text: str) -> bool:
        """Quick boolean check."""
        return self.predict(text)["label"] == "spam"

    # ──────────────────────────────────────────
    # Model info
    # ──────────────────────────────────────────

    def info(self) -> Dict:
        """Return metadata about the loaded model."""
        return self.meta


# ─────────────────────────────────────────────
# CLI usage
# ─────────────────────────────────────────────
if __name__ == "__main__":
    predictor = SpamPredictor()

    test_messages = [
        "WINNER!! You've been selected for a FREE iPhone 14. Click here NOW!",
        "Hey, are you coming to dinner tonight? Let me know.",
        "URGENT: Your bank account is suspended. Verify at fakebank.com",
        "Can you send me the report by 3pm? Thanks.",
        "Congratulations! You won £1000 cash prize. Claim at win.co",
        "Don't forget we have a meeting tomorrow morning at 9.",
    ]

    print("\n" + "─" * 65)
    print("  SMS Spam Classifier — Live Predictions")
    print("─" * 65)

    for msg in test_messages:
        result = predictor.predict(msg)
        label = result["label"].upper()
        conf  = f"{result['confidence']:.1%}" if result["confidence"] else "N/A"
        emoji = "🔴" if label == "SPAM" else "✅"
        print(f"\n  {emoji} [{label}] ({conf} confidence)")
        print(f"     Message : {msg[:65]}...")
