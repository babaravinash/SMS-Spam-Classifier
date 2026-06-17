"""
src/preprocessor.py
-------------------
Text preprocessing pipeline for SMS spam classification.

Steps:
    1. Lowercase conversion
    2. Remove special characters / punctuation
    3. Tokenization
    4. Stopword removal (built-in list, no NLTK dependency)
    5. Simple stemming via suffix stripping
"""

import re
import string
from typing import List


# ─────────────────────────────────────────────
# Common English stopwords (no NLTK required)
# ─────────────────────────────────────────────
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o",
    "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
    "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn",
    "weren", "won", "wouldn",
}

# Suffixes for simple rule-based stemming
SUFFIXES = ["ing", "tion", "ness", "ment", "able", "ible", "er", "est", "ly", "ed", "s"]


def simple_stem(word: str) -> str:
    """
    Minimal suffix-stripping stemmer.
    Only strips suffix if remaining stem is at least 4 characters long.
    """
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def preprocess_text(text: str, use_stemming: bool = True) -> str:
    """
    Full preprocessing pipeline for a single SMS message.

    Args:
        text:          Raw SMS message string
        use_stemming:  Whether to apply suffix stemming

    Returns:
        Cleaned, space-joined token string ready for vectorization
    """
    # 1. Remove URLs (before lowercase)
    text = re.sub(r"http\S+|www\S+", " url ", text)

    # 2. Remove phone numbers (before lowercase so placeholder survives)
    text = re.sub(r"\b\d{5,}\b", " phonenumber ", text)

    # 3. Remove currency + amount (before lowercase)
    text = re.sub(r"[£$€]\s*\d+[\d,]*", " moneymention ", text)

    # 4. Lowercase
    text = text.lower()

    # 5. Remove punctuation & special chars (keep alphanumerics + spaces)
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # 6. Tokenize (simple whitespace split)
    tokens: List[str] = text.split()

    # 7. Remove stopwords and very short tokens
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]

    # 8. Optional stemming (protect placeholder tokens)
    PROTECTED = {"url", "phonenumber", "moneymention"}
    if use_stemming:
        tokens = [t if t in PROTECTED else simple_stem(t) for t in tokens]

    return " ".join(tokens)


def preprocess_series(series, use_stemming: bool = True):
    """
    Apply preprocessing to a pandas Series of SMS messages.

    Args:
        series:        pd.Series of raw message strings
        use_stemming:  Whether to apply suffix stemming

    Returns:
        pd.Series of cleaned strings
    """
    return series.apply(lambda x: preprocess_text(str(x), use_stemming=use_stemming))


# ─────────────────────────────────────────────
# Quick sanity-check
# ─────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        "WINNER!! You've won a FREE iPhone! Call 08001234567 NOW!",
        "Hey, are you coming to the party tonight? Let me know :)",
        "Claim your £1000 prize at http://fakesite.com immediately!",
        "Can you pick up some milk on the way home? Thanks!",
    ]
    print("─" * 60)
    print("Preprocessing Examples")
    print("─" * 60)
    for msg in samples:
        cleaned = preprocess_text(msg)
        print(f"  RAW : {msg}")
        print(f"  OUT : {cleaned}")
        print()
