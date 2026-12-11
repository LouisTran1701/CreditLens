"""Shared dataset loading, multi-metric evaluation, plotting, and submission helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

RANDOM_STATE = 42
TARGET = "loan_default"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

LABELED_PATH = DATA_DIR / "Assignment3-Loan-Dataset-1.csv"
UNKNOWN_PATH = DATA_DIR / "Assignment3-Unknown-Dataset-1.csv"
SAMPLE_SUB_PATH = DATA_DIR / "Assignment3-Kaggle-Submission-Sample.csv"


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load labeled, unknown, and exact 80/20 stratified train/test split from EDA."""
    df_raw = pd.read_csv(LABELED_PATH)
    df_unknown = pd.read_csv(UNKNOWN_PATH)
    train_df, test_df = train_test_split(
        df_raw,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df_raw[TARGET],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return df_raw, train_df, test_df, df_unknown


def get_cv(n_splits: int = 5) -> StratifiedKFold:
    """Return consistent StratifiedKFold splitter."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def find_best_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    low: float = 0.20,
    high: float = 0.70,
    steps: int = 101,
) -> tuple[float, float]:
    """Find probability threshold maximizing F1 on out-of-fold predictions."""
    thresholds = np.linspace(low, high, steps)
    best_t, best_f1 = 0.50, -1.0
    for t in thresholds:
        score = f1_score(y_true, (y_prob >= t).astype(int))
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return round(best_t, 4), best_f1


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute a comprehensive set of binary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))),
        "f1": float(f1_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def plot_evaluation_diagnostics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    model_name: str,
) -> None:
    """Plot Confusion Matrix, ROC Curve, and F1/Precision-Recall Diagnostics."""
    y_pred = (y_prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["No Default (0)", "Default (1)"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False, values_format="d"
    )
    axes[0].set_title(f"{model_name} — Confusion Matrix (t={threshold:.3f})", fontweight="bold")

    # 2. ROC Curve
    axes[1].plot(fpr, tpr, color="#2563EB", lw=2.2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], color="#64748B", lw=1.1, linestyle="--")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title(f"{model_name} — ROC Curve", fontweight="bold")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)

    # 3. Precision-Recall Curve
    axes[2].plot(rec_curve, prec_curve, color="#D97706", lw=2.2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[2].axhline(y_true.mean(), color="#64748B", lw=1.1, linestyle="--", label=f"Baseline = {y_true.mean():.3f}")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].set_title(f"{model_name} — Precision-Recall Curve", fontweight="bold")
    axes[2].legend(loc="lower left")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    print(classification_report(y_true, y_pred, target_names=["No Default (0)", "Default (1)"], digits=4))


def save_predictions(
    y_prob_unknown: np.ndarray,
    threshold: float,
    model_slug: str,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Validate and export `<model_slug>_predictions.csv` matching the output schema."""
    results_dir.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(SAMPLE_SUB_PATH)
    preds = (np.asarray(y_prob_unknown) >= threshold).astype(int)

    if len(preds) != len(sample):
        raise ValueError(f"Expected {len(sample)} predictions, got {len(preds)}")

    sub = pd.DataFrame(
        {
            "row ID": sample["row ID"],
            "Predicted-Loan-Default": preds,
        }
    )
    assert list(sub.columns) == ["row ID", "Predicted-Loan-Default"]
    assert sub["Predicted-Loan-Default"].isna().sum() == 0
    assert set(sub["Predicted-Loan-Default"].unique()).issubset({0, 1})

    out_path = results_dir / f"{model_slug}_predictions.csv"
    sub.to_csv(out_path, index=False)
    pos_rate = sub["Predicted-Loan-Default"].mean() * 100
    print(
        f"Saved predictions: {out_path} | rows={len(sub):,} | "
        f"predicted_default={int(sub['Predicted-Loan-Default'].sum()):,} ({pos_rate:.2f}%)"
    )
    return out_path


save_submission = save_predictions


def record_model_result(
    model_slug: str,
    model_label: str,
    group: str,
    feature_mode: str,
    best_params: dict[str, Any],
    best_threshold: float,
    oof_metrics_050: dict[str, float],
    oof_metrics_opt: dict[str, float],
    test_metrics_050: dict[str, float],
    test_metrics_opt: dict[str, float],
    submission_path: Path,
    results_dir: Path = RESULTS_DIR,
) -> None:
    """Persist structured evaluation metrics per model safely (no parallel write races)."""
    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_slug": model_slug,
        "model_label": model_label,
        "group": group,
        "feature_mode": feature_mode,
        "best_params": {k: (str(v) if not isinstance(v, (int, float, bool, type(None))) else v) for k, v in best_params.items()},
        "best_threshold": best_threshold,
        "oof_at_050": oof_metrics_050,
        "oof_at_opt": oof_metrics_opt,
        "test_at_050": test_metrics_050,
        "test_at_opt": test_metrics_opt,
        "predictions_file": submission_path.name,
    }
    (metrics_dir / f"{model_slug}.json").write_text(json.dumps(payload, indent=2))


def load_all_model_results(results_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    """Load all per-model metric JSON files sorted by model filename."""
    metrics_dir = results_dir / "metrics"
    if not metrics_dir.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(metrics_dir.glob("*.json"))]
