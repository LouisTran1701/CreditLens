"""Compare original and fold-trained risk features for the four tree models."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from .eval_utils import RANDOM_STATE, TARGET, get_cv
from .features import (
    build_features, fit_risk_cutoffs, loan_measurements,
    make_sklearn_preprocessor, risk_indicators,
)


VIEWS = ("original", "original+indicators", "indicators")
PARAMETERS = {
    "random_forest": [
        dict(n_estimators=300, criterion="entropy", max_depth=20, min_samples_leaf=2, max_features=0.4),
        dict(n_estimators=300, criterion="gini", max_depth=14, min_samples_leaf=4, max_features=1.0),
    ],
    "xgboost": [
        dict(n_estimators=280, learning_rate=0.02, max_depth=6, min_child_weight=5,
             colsample_bytree=0.75, reg_lambda=3, subsample=0.8),
        dict(n_estimators=400, learning_rate=0.05, max_depth=3, min_child_weight=5,
             colsample_bytree=1.0, reg_lambda=3, subsample=0.9),
    ],
    "catboost": [
        dict(iterations=486, learning_rate=0.04, depth=6, l2_leaf_reg=3),
        dict(iterations=600, learning_rate=0.05, depth=4, l2_leaf_reg=5),
    ],
    "lightgbm": [
        dict(n_estimators=452, learning_rate=0.02, num_leaves=15, min_child_samples=60,
             colsample_bytree=0.75, reg_lambda=5, subsample=0.8, subsample_freq=1),
        dict(n_estimators=220, learning_rate=0.08, num_leaves=15, min_child_samples=20),
    ],
}


def feature_pairs(slug, training, other, views):
    """Fit on training rows and apply the same cutoffs, encodings and column order to both sets."""
    if "indicators" in views or "original+indicators" in views:
        measures = loan_measurements(training)
        cuts = fit_risk_cutoffs(measures, training[TARGET])
        train_flags = risk_indicators(measures, cuts)
        other_flags = risk_indicators(loan_measurements(other), cuts)
    if "original" in views or "original+indicators" in views:
        mode = "tree_pruned" if slug == "lightgbm" else "tree"
        train_raw, numeric, cats = build_features(training, mode)
        other_raw, _, _ = build_features(other, mode)
        if slug == "random_forest":
            pre = make_sklearn_preprocessor(numeric, cats, scale_numeric=False).set_output(transform="pandas")
            train_raw = pre.fit_transform(train_raw)
            other_raw = pre.transform(other_raw)
        elif slug in ("xgboost", "lightgbm"):
            for col in cats:
                train_raw[col] = train_raw[col].astype("category")
                other_raw[col] = other_raw[col].astype(train_raw[col].dtype)
    for view in views:
        if view == "original":
            yield view, train_raw, other_raw
        elif view == "indicators":
            yield view, train_flags, other_flags
        elif view == "original+indicators":
            yield view, pd.concat([train_raw, train_flags], axis=1), pd.concat([other_raw, other_flags], axis=1)
        else:
            raise ValueError(f"Unknown feature view {view!r}")


def fit_classifier(slug, params, X, y):
    if slug == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=2, **params)
    elif slug == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(random_state=RANDOM_STATE, n_jobs=2, enable_categorical=True, **params)
    elif slug == "catboost":
        from catboost import CatBoostClassifier
        cats = list(X.select_dtypes(exclude="number").columns)
        model = CatBoostClassifier(
            random_seed=RANDOM_STATE, thread_count=2, cat_features=cats,
            allow_writing_files=False, verbose=False, **params,
        )
    elif slug == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(random_state=RANDOM_STATE, n_jobs=2, verbosity=-1, **params)
    else:
        raise ValueError(f"Unknown classifier {slug!r}")
    return model.fit(X, y)


def accuracy_threshold(y, probabilities):
    """Choose by OOF accuracy, breaking ties toward the fixed 0.50 reference."""
    thresholds = np.arange(20, 81) / 100
    correct = ((probabilities[:, None] >= thresholds) == y[:, None]).sum(axis=0)
    best = thresholds[correct == correct.max()]
    return float(best[np.argmin(np.abs(best - 0.50))])


def select_configuration(slug, training):
    """Select one feature view, parameter set and threshold using only training OOF predictions."""
    y = training[TARGET].to_numpy()
    grid = PARAMETERS[slug]
    oof = {(view, i): np.full(len(y), np.nan) for view in VIEWS for i in range(len(grid))}
    folds = list(get_cv().split(training, y))
    for fold, (fit, valid) in enumerate(folds, 1):
        for view, X_fit, X_valid in feature_pairs(slug, training.iloc[fit], training.iloc[valid], VIEWS):
            for i, params in enumerate(grid):
                model = fit_classifier(slug, params, X_fit, y[fit])
                oof[view, i][valid] = model.predict_proba(X_valid)[:, 1]
        print(f"Completed fold {fold}/{len(folds)}", flush=True)

    rows = []
    for (view, i), probabilities in oof.items():
        if not np.isfinite(probabilities).all():
            raise ValueError(f"Incomplete OOF probabilities for {slug}, {view}, candidate {i}")
        threshold = accuracy_threshold(y, probabilities)
        correct = (probabilities >= threshold) == y
        rows.append({
            "features": view, "candidate": i, "threshold": threshold,
            "oof_accuracy": correct.mean(),
            "oof_accuracy_050": ((probabilities >= 0.50) == y).mean(),
            "oof_log_loss": log_loss(y, probabilities),
            **{f"fold_{j}": correct[valid].mean() for j, (_, valid) in enumerate(folds, 1)},
        })
    trials = pd.DataFrame(rows).sort_values(
        ["oof_accuracy", "oof_log_loss"], ascending=[False, True], kind="stable",
    ).reset_index(drop=True)
    winner = trials.iloc[0]
    key = (winner["features"], int(winner["candidate"]))
    return trials, grid[key[1]], oof[key]


def refit_predict(slug, view, params, training, other):
    _, X_fit, X_other = next(feature_pairs(slug, training, other, [view]))
    model = fit_classifier(slug, params, X_fit, training[TARGET])
    importance = pd.Series(model.feature_importances_, index=X_fit.columns)
    return model.predict_proba(X_other)[:, 1], importance
