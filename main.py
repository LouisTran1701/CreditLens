"""CLI entry point for benchmark summary, champion MLP training, and inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import (
    DEFAULT_ARTIFACT_PATH, DEFAULT_FOLDS, DEFAULT_UNLABELED_PATH,
    FEATURE_MODE, MODEL_LABEL, RESULTS_DIR,
)
from src.data import resolve_dataset_path
from src.evaluation import load_all_model_results
from src.inference import predict_csv
from src.training import train_mlp


def cmd_summary() -> None:
    """Display the saved research benchmark."""
    results = load_all_model_results()
    if not results:
        print("No metric files found in results/metrics/.")
        return

    rows = []
    for data in results:
        test = data["test_at_opt"]
        rows.append(
            (
                data["model_label"],
                data["feature_mode"],
                data["best_threshold"],
                test["roc_auc"],
                test["pr_auc"],
                test["f1"],
                test["accuracy"],
            )
        )

    rows.sort(key=lambda r: r[3], reverse=True)
    header = (
        f"{'Model':<28} {'Feature Mode':<20} {'Thresh':>6} "
        f"{'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>8} {'Acc':>8}"
    )
    print(header)
    print("-" * len(header))
    for label, mode, thresh, roc, pr, f1, acc in rows:
        print(f"{label:<28} {mode:<20} {thresh:>6.2f} {roc:>8.4f} {pr:>8.4f} {f1:>8.4f} {acc:>8.4f}")


def cmd_train(args: argparse.Namespace) -> None:
    """Train the champion Neural Network (MLP) pipeline and save the model artifact."""
    result = train_mlp(
        data_path=Path(args.data) if args.data else None,
        unlabeled_path=Path(args.unlabeled) if args.unlabeled else None,
        tune=args.tune,
        n_splits=args.folds,
        artifact_path=Path(args.artifact),
        results_dir=Path(args.results_dir),
        save_outputs=not args.no_save_outputs,
    )
    t = result["best_threshold"]
    oof = result["oof_at_opt"]
    test = result["test_at_opt"]

    print(f"\nChampion Model: {MODEL_LABEL} [{FEATURE_MODE}]")
    print(f"Best Params    : {result['best_params']}")
    print(f"Best Threshold : {t:.2f}")
    print(
        f"{args.folds}-Fold CV OOF  : ROC-AUC={oof['roc_auc']:.4f} | PR-AUC={oof['pr_auc']:.4f} | "
        f"F1={oof['f1']:.4f} | Acc={oof['accuracy']:.4f}"
    )
    print(
        f"Holdout Test   : ROC-AUC={test['roc_auc']:.4f} | PR-AUC={test['pr_auc']:.4f} | "
        f"F1={test['f1']:.4f} | Acc={test['accuracy']:.4f}"
    )
    print(f"Saved artifact : {result['artifact_path']}")


def cmd_predict(args: argparse.Namespace) -> None:
    """Run batch inference using a saved MLP pipeline artifact."""
    out_path = predict_csv(
        input_path=resolve_dataset_path(args.input, DEFAULT_UNLABELED_PATH, require_target=False),
        output_path=Path(args.output),
        artifact_path=Path(args.artifact),
        threshold=args.threshold,
    )
    print(f"Predictions written to: {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Loan Default Prediction CLI (benchmark summary, MLP training, and inference)."
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser(
        "summary",
        help="Print the 10-model benchmark table from results/metrics/ (default).",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Train the MLP classifier and export its pipeline.",
        description="Train only the MLP classifier. --tune compares MLP configurations within CV.",
    )
    train_parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to labeled training CSV (defaults to data/loan_dataset.csv or auto-discovered CSV in data/).",
    )
    train_parser.add_argument(
        "--unlabeled",
        type=str,
        default=None,
        help="Optional path to unlabeled CSV for batch prediction export.",
    )
    train_parser.add_argument(
        "--tune",
        action="store_true",
        help="Run grid search over MLP candidate architectures instead of using the winning config.",
    )
    train_parser.add_argument(
        "--folds",
        type=int,
        default=DEFAULT_FOLDS,
        help="Number of stratified CV folds (default: %(default)s).",
    )
    train_parser.add_argument(
        "--artifact",
        type=str,
        default=str(DEFAULT_ARTIFACT_PATH),
        help=f"Output path for the serialized joblib pipeline (default: {DEFAULT_ARTIFACT_PATH}).",
    )
    train_parser.add_argument("--results-dir", default=str(RESULTS_DIR / "training"))
    train_parser.add_argument(
        "--no-save-outputs",
        action="store_true",
        help="Skip metrics and optional prediction exports under results/training/.",
    )

    predict_parser = subparsers.add_parser(
        "predict",
        help="Generate loan default predictions for a CSV file using a trained MLP artifact.",
    )
    predict_parser.add_argument(
        "--input",
        type=str,
        default=None,
        help=f"Path to input CSV file (default: {DEFAULT_UNLABELED_PATH}).",
    )
    predict_parser.add_argument(
        "--output",
        type=str,
        default=str(RESULTS_DIR / "mlp_inference_predictions.csv"),
        help="Path to write output predictions CSV.",
    )
    predict_parser.add_argument(
        "--artifact",
        type=str,
        default=str(DEFAULT_ARTIFACT_PATH),
        help=f"Path to saved joblib pipeline artifact (default: {DEFAULT_ARTIFACT_PATH}).",
    )
    predict_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional probability threshold override (defaults to the artifact's CV-optimized threshold).",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command in (None, "summary"):
        cmd_summary()
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "predict":
        cmd_predict(args)


if __name__ == "__main__":
    main()
