"""
train_pipeline.py
-----------------
End-to-end training pipeline for the SMS Spam Classifier.

Usage:
    python train_pipeline.py

Outputs:
    models/tfidf_vectorizer.pkl   — fitted TF-IDF vectorizer
    models/spam_classifier.pkl    — best classification model
    models/training_report.csv    — benchmarking results

Pipeline steps:
    1. Load / generate dataset
    2. Preprocess text
    3. Train/test split
    4. TF-IDF feature extraction
    5. Benchmark multiple models
    6. Select best model
    7. Persist artefacts
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ── project imports ───────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from data.generate_dataset import load_or_generate
from src.preprocessor import preprocess_series
from src.feature_extractor import SMSTfidfExtractor
from src.trainer import (
    benchmark_models,
    select_best_model,
    save_model,
    print_classification_report,
)

# ── config ────────────────────────────────────────────────────────────
DATA_DIR       = "data"
MODELS_DIR     = "models"
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
MODEL_PATH      = os.path.join(MODELS_DIR, "spam_classifier.pkl")
REPORT_PATH     = os.path.join(MODELS_DIR, "training_report.csv")
META_PATH       = os.path.join(MODELS_DIR, "model_meta.json")

TEST_SIZE      = 0.20
RANDOM_STATE   = 42


def run():
    print("\n" + "█" * 65)
    print("  SMS SPAM CLASSIFIER — TRAINING PIPELINE")
    print("█" * 65 + "\n")

    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── Step 1: Load data ────────────────────────────────────────────
    print("[1/6] Loading dataset...")
    df = load_or_generate(DATA_DIR)
    print(f"      Total messages : {len(df):,}")
    print(f"      Spam           : {(df['label'] == 'spam').sum():,}")
    print(f"      Ham            : {(df['label'] == 'ham').sum():,}")

    # ── Step 2: Preprocess ───────────────────────────────────────────
    print("\n[2/6] Preprocessing text...")
    df["clean_text"] = preprocess_series(df["message"])
    print(f"      Sample raw  : {df['message'].iloc[0][:60]}")
    print(f"      Sample clean: {df['clean_text'].iloc[0][:60]}")

    # ── Step 3: Encode labels & split ────────────────────────────────
    print("\n[3/6] Encoding labels and splitting data...")
    le = LabelEncoder()
    y = le.fit_transform(df["label"])          # ham=0, spam=1
    X_raw = df["clean_text"]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"      Train size : {len(X_train_raw):,}")
    print(f"      Test size  : {len(X_test_raw):,}")

    # ── Step 4: TF-IDF vectorization ─────────────────────────────────
    print("\n[4/6] Extracting TF-IDF features...")
    extractor = SMSTfidfExtractor()
    X_train = extractor.fit_transform(X_train_raw)
    X_test  = extractor.transform(X_test_raw)
    print(f"      Feature matrix (train) : {X_train.shape}")
    print(f"      Feature matrix (test)  : {X_test.shape}")

    # ── Step 5: Benchmark models ──────────────────────────────────────
    print("\n[5/6] Benchmarking models...")
    results_df, models_dict = benchmark_models(X_train, y_train, X_test, y_test)

    # ── Step 6: Select and persist best model ────────────────────────
    print("\n[6/6] Saving artefacts...")
    best_model, best_name = select_best_model(results_df, models_dict)

    extractor.save(VECTORIZER_PATH)
    save_model(best_model, MODEL_PATH)
    results_df.to_csv(REPORT_PATH)
    print(f"      Benchmark report → {REPORT_PATH}")

    # Save metadata
    meta = {
        "best_model": best_name,
        "accuracy":   float(results_df.loc[best_name, "accuracy"]),
        "precision":  float(results_df.loc[best_name, "precision"]),
        "recall":     float(results_df.loc[best_name, "recall"]),
        "f1":         float(results_df.loc[best_name, "f1"]),
        "vocab_size": extractor.vocab_size,
        "train_size": int(X_train.shape[0]),
        "test_size":  int(X_test.shape[0]),
        "label_classes": le.classes_.tolist(),
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"      Metadata          → {META_PATH}")

    # Detailed classification report for best model
    print_classification_report(best_model, X_test, y_test)

    print("\n" + "█" * 65)
    print("  TRAINING COMPLETE")
    print(f"  Best model   : {best_name}")
    print(f"  Accuracy     : {meta['accuracy']:.1%}")
    print(f"  Precision    : {meta['precision']:.1%}")
    print(f"  Recall       : {meta['recall']:.1%}")
    print(f"  F1 Score     : {meta['f1']:.1%}")
    print("█" * 65 + "\n")

    return extractor, best_model, meta


if __name__ == "__main__":
    run()
