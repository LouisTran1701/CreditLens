"""Print a summary table of model evaluation metrics from results/metrics/."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    metrics_dir = Path(__file__).resolve().parent / "results" / "metrics"
    metric_files = sorted(metrics_dir.glob("*.json"))
    if not metric_files:
        print("No metric files found in results/metrics/.")
        return

    rows = []
    for path in metric_files:
        with path.open() as f:
            data = json.load(f)
        test = data["test_at_opt"]
        rows.append((
            data["model_label"],
            data["feature_mode"],
            data["best_threshold"],
            test["roc_auc"],
            test["pr_auc"],
            test["f1"],
            test["accuracy"],
        ))

    rows.sort(key=lambda r: r[3], reverse=True)
    header = f"{'Model':<28} {'Feature Mode':<20} {'Thresh':>6} {'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>8} {'Acc':>8}"
    print(header)
    print("-" * len(header))
    for label, mode, thresh, roc, pr, f1, acc in rows:
        print(f"{label:<28} {mode:<20} {thresh:>6.2f} {roc:>8.4f} {pr:>8.4f} {f1:>8.4f} {acc:>8.4f}")


if __name__ == "__main__":
    main()
