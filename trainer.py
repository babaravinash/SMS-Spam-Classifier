"""
src/trainer.py
--------------
Model training, benchmarking, and selection for SMS spam classification.

Models benchmarked:
    - Multinomial Naive Bayes   (TF-IDF baseline — fast, strong for text)
    - Logistic Regression       (strong linear baseline)
    - Linear SVC                (best accuracy/speed trade-off for text)
    - Random Forest             (ensemble, captures non-linear patterns)

Selection criterion: Precision (minimize false positives on ham messages)
"""

import os
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
from typing import Dict, Tuple, Any


# ─────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────
CANDIDATE_MODELS: Dict[str, Any] = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(
        C=1.0, max_iter=1000, solver="lbfgs", random_state=42
    ),
    "Linear SVC": CalibratedClassifierCV(
        LinearSVC(C=1.0, max_iter=2000, random_state=42), cv=3
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=20, random_state=42, n_jobs=-1
    ),
}


def evaluate_model(model, X_test, y_test, label_encoder=None) -> Dict[str, float]:
    """Compute full classification metrics for a fitted model."""
    y_pred = model.predict(X_test)

    try:
        y_proba = model.predict_proba(X_test)[:, 1]
        auc = round(roc_auc_score(y_test, y_proba), 4)
    except Exception:
        auc = None

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
        "roc_auc":   auc,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    return metrics


def benchmark_models(
    X_train, y_train, X_test, y_test, cv_folds: int = 5
) -> pd.DataFrame:
    """
    Train and evaluate all candidate models.

    Returns:
        DataFrame with metrics for each model, sorted by precision descending.
    """
    results = []

    print("\n" + "═" * 65)
    print("  Model Benchmarking")
    print("═" * 65)

    for name, model in CANDIDATE_MODELS.items():
        print(f"\n  ▶ Training: {name}")
        t0 = time.time()

        # Cross-validation on training set
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")

        # Fit on full training set and evaluate on test set
        model.fit(X_train, y_train)
        elapsed = time.time() - t0

        metrics = evaluate_model(model, X_test, y_test)
        metrics["model"] = name
        metrics["train_time_s"] = round(elapsed, 2)
        metrics["cv_f1_mean"] = round(cv_scores.mean(), 4)
        metrics["cv_f1_std"] = round(cv_scores.std(), 4)
        results.append(metrics)

        print(f"     Accuracy : {metrics['accuracy']:.4f}")
        print(f"     Precision: {metrics['precision']:.4f}")
        print(f"     Recall   : {metrics['recall']:.4f}")
        print(f"     F1       : {metrics['f1']:.4f}")
        print(f"     Train    : {elapsed:.2f}s")

    df = pd.DataFrame(results).set_index("model")
    df_sorted = df.sort_values("precision", ascending=False)

    print("\n" + "═" * 65)
    print("  Results Summary (sorted by precision)")
    print("═" * 65)
    display_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "cv_f1_mean"]
    print(df_sorted[display_cols].to_string())

    return df_sorted, CANDIDATE_MODELS


def select_best_model(results_df: pd.DataFrame, models_dict: Dict) -> Tuple[Any, str]:
    """Select best model by precision (minimize false positives)."""
    best_name = results_df["precision"].idxmax()
    best_model = models_dict[best_name]
    print(f"\n[Trainer] ✓ Best model selected: {best_name}")
    print(f"          Precision: {results_df.loc[best_name, 'precision']:.4f}")
    print(f"          Accuracy : {results_df.loc[best_name, 'accuracy']:.4f}")
    return best_model, best_name


def save_model(model, path: str):
    """Save fitted model to disk via pickle."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[Trainer] Model saved → {path}")


def load_model(path: str):
    """Load a previously saved model from disk."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"[Trainer] Model loaded ← {path}")
    return model


def print_classification_report(model, X_test, y_test, target_names=("ham", "spam")):
    """Print a detailed sklearn classification report."""
    y_pred = model.predict(X_test)
    print("\n" + "─" * 65)
    print("  Classification Report")
    print("─" * 65)
    print(classification_report(y_test, y_pred, target_names=target_names))
    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:\n  {cm}")
    tn, fp, fn, tp = cm.ravel()
    print(f"\n  True Negatives  (ham  → ham)  : {tn}")
    print(f"  False Positives (ham  → spam) : {fp}  ← minimize this!")
    print(f"  False Negatives (spam → ham)  : {fn}")
    print(f"  True Positives  (spam → spam) : {tp}")
