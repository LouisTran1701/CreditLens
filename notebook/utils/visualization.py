"""Diagnostic plots for the benchmark notebooks."""
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, average_precision_score, classification_report,
    confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve,
)


def plot_evaluation_diagnostics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    model_name: str,
) -> None:
    """Plot Confusion Matrix, ROC Curve, and F1/Precision-Recall Diagnostics."""
    import matplotlib.pyplot as plt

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
