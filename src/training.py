"""MLP training, optional tuning, holdout evaluation and full-data refit."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    BEST_MLP_PARAMS, DEFAULT_ARTIFACT_PATH, DEFAULT_FOLDS, DEFAULT_LABELED_PATH,
    FEATURE_MODE, MLP_PARAM_GRID, ORIGINAL_DATASET, MODEL_GROUP, MODEL_LABEL, MODEL_SLUG,
    RANDOM_STATE, RESULTS_DIR,
)
from .data import resolve_dataset_path, save_predictions, split_labeled
from .evaluation import accuracy_threshold, compute_metrics, get_cv, record_model_result
from .features import RiskIndicatorsTransformer
from .schema import FEATURES, TARGET, validate_frame


def build_mlp_pipeline(
    params: dict[str, Any] | None = None,
    include_counters: bool = True,
) -> Pipeline:
    """Build a leak-free sklearn Pipeline: RiskIndicatorsTransformer -> StandardScaler -> MLP."""
    return Pipeline([
        ("risk_indicators", RiskIndicatorsTransformer(include_counters=include_counters)),
        *_mlp_steps(params),
    ])


def _mlp_steps(params: dict[str, Any] | None) -> list[tuple[str, Any]]:
    """Use fresh, identical scaling and MLP steps for tuning, CV and refitting."""
    config = BEST_MLP_PARAMS if params is None else params
    return [
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(random_state=RANDOM_STATE, **config)),
    ]


def evaluate_cv(
    train_df: pd.DataFrame,
    params: dict[str, Any] | None = None,
    n_splits: int = DEFAULT_FOLDS,
) -> tuple[np.ndarray, float]:
    """Run fold-safe Stratified CV on `train_df` and return OOF probabilities + optimal threshold."""
    X = train_df[FEATURES]
    y_train = train_df[TARGET].to_numpy()
    cv = get_cv(n_splits)
    oof_prob = np.zeros(len(y_train), dtype=float)

    for tr_idx, va_idx in cv.split(train_df, y_train):
        pipe = build_mlp_pipeline(params)
        pipe.fit(X.iloc[tr_idx], y_train[tr_idx])
        oof_prob[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]

    best_threshold = accuracy_threshold(y_train, oof_prob)
    return oof_prob, best_threshold


def tune_mlp(
    train_df: pd.DataFrame,
    param_grid: list[dict[str, Any]] | None = None,
    n_splits: int = DEFAULT_FOLDS,
) -> tuple[dict[str, Any], np.ndarray, float]:
    """Select the best MLP configuration over `param_grid` using fold-safe Stratified CV."""
    grid = MLP_PARAM_GRID if param_grid is None else param_grid
    if not grid:
        raise ValueError("Provide at least one MLP configuration")
    X = train_df[FEATURES]
    y_train = train_df[TARGET].to_numpy()
    cv = get_cv(n_splits)

    # Fit RiskIndicatorsTransformer once per fold to avoid recomputing identical cutoffs across candidates.
    fold_data: list[tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]] = []
    for tr_idx, va_idx in cv.split(train_df, y_train):
        transformer = RiskIndicatorsTransformer(include_counters=True)
        X_tr = transformer.fit_transform(X.iloc[tr_idx], y_train[tr_idx])
        X_va = transformer.transform(X.iloc[va_idx])
        fold_data.append((tr_idx, va_idx, X_tr, X_va))

    best_key: tuple[float, float] | None = None
    best_params: dict[str, Any] = grid[0]
    best_oof = np.zeros(len(y_train), dtype=float)
    best_threshold = 0.50

    for params in grid:
        oof = np.zeros(len(y_train), dtype=float)
        for tr_idx, va_idx, X_tr, X_va in fold_data:
            est = Pipeline(_mlp_steps(params))
            est.fit(X_tr, y_train[tr_idx])
            oof[va_idx] = est.predict_proba(X_va)[:, 1]

        t_opt = accuracy_threshold(y_train, oof)
        acc_opt = accuracy_score(y_train, (oof >= t_opt).astype(int))
        ll = log_loss(y_train, np.clip(oof, 1e-6, 1 - 1e-6))
        key = (round(acc_opt, 6), -round(ll, 6))
        if best_key is None or key > best_key:
            best_key = key
            best_params = params
            best_oof = oof
            best_threshold = t_opt

    return best_params, best_oof, best_threshold


def train_mlp(
    data_path: Path | None = None,
    unlabeled_path: Path | None = None,
    tune: bool = False,
    n_splits: int = DEFAULT_FOLDS,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    results_dir: Path = RESULTS_DIR / "training",
    save_outputs: bool = True,
) -> dict[str, Any]:
    """End-to-end training pipeline: stratified CV -> holdout eval -> full refit -> export artifact."""
    if n_splits < 2:
        raise ValueError("Expected at least two CV folds")
    path = resolve_dataset_path(data_path, DEFAULT_LABELED_PATH, require_target=True)
    df_raw = validate_frame(pd.read_csv(path), labeled=True)
    dataset_sha256 = sha256(path.read_bytes()).hexdigest()
    if (Path(artifact_path).resolve() == DEFAULT_ARTIFACT_PATH.resolve()
            and (dataset_sha256, len(df_raw)) != ORIGINAL_DATASET):
        raise ValueError("The serving path requires the original 20,000-row dataset. "
                         "Use a separate --artifact for experiments.")
    if df_raw[TARGET].value_counts().min() < 2:
        raise ValueError("Each class needs at least two rows for stratification")
    train_df, test_df = split_labeled(df_raw)
    if test_df[TARGET].nunique() != 2 or train_df[TARGET].value_counts().min() < n_splits:
        raise ValueError("Need both classes in holdout and at least one of each per CV fold")
    df_unknown = None
    if save_outputs and unlabeled_path is not None:
        df_unknown = pd.read_csv(unlabeled_path, dtype={"row ID": str})
        unknown_features = validate_frame(df_unknown)
    y_train = train_df[TARGET].to_numpy()
    y_test = test_df[TARGET].to_numpy()
    y_full = df_raw[TARGET].to_numpy()

    if tune:
        best_params, oof_prob, best_threshold = tune_mlp(train_df, n_splits=n_splits)
    else:
        best_params = dict(BEST_MLP_PARAMS)
        oof_prob, best_threshold = evaluate_cv(train_df, params=best_params, n_splits=n_splits)

    oof_050 = compute_metrics(y_train, oof_prob, threshold=0.50)
    oof_opt = compute_metrics(y_train, oof_prob, threshold=best_threshold)

    # Fit on 80% training split and evaluate once on the untouched 20% holdout test split.
    holdout_pipe = build_mlp_pipeline(best_params).fit(train_df[FEATURES], y_train)
    test_prob = holdout_pipe.predict_proba(test_df[FEATURES])[:, 1]
    test_050 = compute_metrics(y_test, test_prob, threshold=0.50)
    test_opt = compute_metrics(y_test, test_prob, threshold=best_threshold)

    # Refit on 100% of labeled data for deployment and unlabeled inference.
    full_pipe = build_mlp_pipeline(best_params).fit(df_raw[FEATURES], y_full)

    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "metadata": {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "dataset_sha256": dataset_sha256,
            "rows": len(df_raw),
            "features": FEATURES,
            "folds": n_splits,
            "seed": RANDOM_STATE,
            "tuned": tune,
            "threshold_objective": "oof_accuracy",
        },
        "pipeline": full_pipe,
        "threshold": best_threshold,
        "model_slug": MODEL_SLUG,
        "model_label": MODEL_LABEL,
        "group": MODEL_GROUP,
        "feature_mode": FEATURE_MODE,
        "best_params": best_params,
        "oof_at_050": oof_050,
        "oof_at_opt": oof_opt,
        "test_at_050": test_050,
        "test_at_opt": test_opt,
    }
    # A failed serialization must leave the previous model usable.
    with NamedTemporaryFile(dir=artifact_path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        joblib.dump(bundle, temporary)
        temporary.replace(artifact_path)
    finally:
        temporary.unlink(missing_ok=True)

    predictions_path: Path | None = None
    if save_outputs:
        if df_unknown is not None:
            unknown_prob = full_pipe.predict_proba(unknown_features)[:, 1]
            row_ids = df_unknown["row ID"] if "row ID" in df_unknown.columns else None
            predictions_path = save_predictions(
                y_prob_unknown=unknown_prob,
                threshold=best_threshold,
                model_slug=MODEL_SLUG,
                results_dir=results_dir,
                row_ids=row_ids,
            )
        record_model_result(
            model_slug=MODEL_SLUG,
            model_label=MODEL_LABEL,
            group=MODEL_GROUP,
            feature_mode=FEATURE_MODE,
            best_params=best_params,
            best_threshold=best_threshold,
            oof_metrics_050=oof_050,
            oof_metrics_opt=oof_opt,
            test_metrics_050=test_050,
            test_metrics_opt=test_opt,
            predictions_path=predictions_path,
            results_dir=results_dir,
        )

    return {
        "artifact_path": artifact_path,
        "predictions_path": predictions_path,
        "best_params": best_params,
        "best_threshold": best_threshold,
        "oof_at_050": oof_050,
        "oof_at_opt": oof_opt,
        "test_at_050": test_050,
        "test_at_opt": test_opt,
    }
