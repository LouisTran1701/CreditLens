"""Cross-validation, decision thresholds and model performance reports."""
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .config import DEFAULT_FOLDS, RANDOM_STATE, RESULTS_DIR


def get_cv(n_splits: int = DEFAULT_FOLDS) -> StratifiedKFold:
    """Return consistent StratifiedKFold splitter."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def accuracy_threshold(y, probabilities):
    """Choose by OOF accuracy, breaking ties toward the fixed 0.50 reference."""
    thresholds = np.arange(20, 81) / 100
    correct = ((probabilities[:, None] >= thresholds) == y[:, None]).sum(axis=0)
    best = thresholds[correct == correct.max()]
    return float(best[np.argmin(np.abs(best - 0.50))])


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
    predictions_path: Path | None = None,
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
        "predictions_file": predictions_path.name if predictions_path is not None else None,
    }
    (metrics_dir / f"{model_slug}.json").write_text(json.dumps(payload, indent=2))


def load_all_model_results(results_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    """Load all per-model metric JSON files sorted by model filename."""
    metrics_dir = results_dir / "metrics"
    if not metrics_dir.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(metrics_dir.glob("*.json"))]
