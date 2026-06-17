"""
tests/test_pipeline.py
----------------------
Unit and integration tests for the SMS Spam Classifier pipeline.

Run with:
    python -m pytest tests/ -v

Or individually:
    python tests/test_pipeline.py
"""

import os
import sys
import unittest
import tempfile
import shutil
import json
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessor import preprocess_text, preprocess_series
from src.feature_extractor import SMSTfidfExtractor


# ═══════════════════════════════════════════════
# Test: Preprocessor
# ═══════════════════════════════════════════════
class TestPreprocessor(unittest.TestCase):

    def test_lowercase_conversion(self):
        result = preprocess_text("HELLO WORLD")
        self.assertEqual(result, result.lower())

    def test_url_replacement(self):
        text = "Visit http://fakesite.com for a prize"
        result = preprocess_text(text)
        self.assertIn("url", result)
        self.assertNotIn("http", result)

    def test_phone_number_replacement(self):
        text = "Call us on 08001234567 now"
        result = preprocess_text(text)
        self.assertIn("phonenumber", result)

    def test_money_mention(self):
        text = "Win £1000 now!"
        result = preprocess_text(text)
        self.assertIn("moneymention", result)

    def test_stopword_removal(self):
        text = "I am going to the store and I will buy some milk"
        result = preprocess_text(text)
        # Common stopwords should be removed
        tokens = result.split()
        stopwords_in_result = {"i", "am", "to", "the", "and", "will", "some"} & set(tokens)
        self.assertEqual(len(stopwords_in_result), 0, f"Stopwords found: {stopwords_in_result}")

    def test_empty_string(self):
        result = preprocess_text("")
        self.assertEqual(result, "")

    def test_only_stopwords(self):
        text = "i am the a an"
        result = preprocess_text(text)
        self.assertEqual(result, "")

    def test_spam_signals_preserved(self):
        text = "FREE winner prize cash urgent claim"
        result = preprocess_text(text)
        # Key spam words should survive preprocessing
        self.assertTrue(len(result) > 0)

    def test_series_preprocessing(self):
        series = pd.Series(["Hello World", "WIN a FREE prize now!", ""])
        result = preprocess_series(series)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result, pd.Series)

    def test_no_stemming_mode(self):
        text = "running quickly"
        result_stemmed   = preprocess_text(text, use_stemming=True)
        result_unstemmed = preprocess_text(text, use_stemming=False)
        # With stemming, words should be shorter or equal
        stem_len   = sum(len(w) for w in result_stemmed.split())
        unstem_len = sum(len(w) for w in result_unstemmed.split())
        self.assertLessEqual(stem_len, unstem_len)


# ═══════════════════════════════════════════════
# Test: Feature Extractor
# ═══════════════════════════════════════════════
class TestFeatureExtractor(unittest.TestCase):

    def setUp(self):
        self.texts = [
            "free winner prize claim now",
            "hello friend party tonight fun",
            "urgent account suspended verify now click",
            "can you pick up milk thanks",
            "win cash reward call number",
            "see you at the gym tomorrow",
        ]
        self.extractor = SMSTfidfExtractor()

    def test_fit_transform_shape(self):
        matrix = self.extractor.fit_transform(self.texts)
        self.assertEqual(matrix.shape[0], len(self.texts))
        self.assertGreater(matrix.shape[1], 0)

    def test_transform_before_fit_raises(self):
        fresh = SMSTfidfExtractor()
        with self.assertRaises(RuntimeError):
            fresh.transform(self.texts)

    def test_vocab_size_after_fit(self):
        self.extractor.fit_transform(self.texts)
        self.assertGreater(self.extractor.vocab_size, 0)

    def test_transform_consistent_shape(self):
        self.extractor.fit_transform(self.texts)
        new_texts = ["free prize winner", "meet me later"]
        matrix = self.extractor.transform(new_texts)
        self.assertEqual(matrix.shape[0], 2)

    def test_save_and_load(self):
        tmpdir = tempfile.mkdtemp()
        try:
            save_path = os.path.join(tmpdir, "test_vectorizer.pkl")
            self.extractor.fit_transform(self.texts)
            self.extractor.save(save_path)
            self.assertTrue(os.path.exists(save_path))

            new_extractor = SMSTfidfExtractor()
            new_extractor.load(save_path)
            matrix = new_extractor.transform(self.texts[:2])
            self.assertEqual(matrix.shape[0], 2)
        finally:
            shutil.rmtree(tmpdir)

    def test_top_features_returns_list(self):
        self.extractor.fit_transform(self.texts)
        n = min(5, self.extractor.vocab_size)
        features = self.extractor.top_features(n)
        self.assertEqual(len(features), n)
        for name, score in features:
            self.assertIsInstance(name, str)
            self.assertIsInstance(score, float)


# ═══════════════════════════════════════════════
# Test: Spam classification logic
# ═══════════════════════════════════════════════
class TestSpamDetectionLogic(unittest.TestCase):
    """
    Integration tests that verify the full preprocessing + vectorization
    pipeline produces different representations for spam vs ham.
    """

    def setUp(self):
        self.spam_msgs = [
            "FREE entry win £1000 prize claim NOW urgent",
            "Congratulations winner selected cash reward call",
            "URGENT account suspended verify immediately click",
        ]
        self.ham_msgs = [
            "Hey are you free for lunch tomorrow",
            "Can you bring the report to the meeting",
            "Happy birthday hope you have a great day",
        ]
        all_msgs = self.spam_msgs + self.ham_msgs
        from src.preprocessor import preprocess_text
        cleaned = [preprocess_text(m) for m in all_msgs]
        self.extractor = SMSTfidfExtractor()
        self.matrix = self.extractor.fit_transform(cleaned)

    def test_spam_and_ham_have_different_features(self):
        """Spam and ham messages should produce distinct TF-IDF vectors."""
        spam_vectors = self.matrix[:3].toarray()
        ham_vectors  = self.matrix[3:].toarray()
        # Average spam vector should differ from average ham vector
        spam_mean = spam_vectors.mean(axis=0)
        ham_mean  = ham_vectors.mean(axis=0)
        self.assertFalse(np.allclose(spam_mean, ham_mean))


# ═══════════════════════════════════════════════
# Manual run
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Running SMS Spam Classifier Tests")
    print("=" * 60 + "\n")
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestPreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestFeatureExtractor))
    suite.addTests(loader.loadTestsFromTestCase(TestSpamDetectionLogic))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
