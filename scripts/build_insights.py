"""Reproduce report sections 2 and 5. Run with python -m scripts.build_insights."""

import itertools
import json
from hashlib import sha256
from math import sqrt

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from api.diagnostics import EXTRA_FEATURES, MISSING_FIELDS, Evaluation, Exploration
from src.config import DEFAULT_LABELED_PATH, ORIGINAL_DATASET, RANDOM_STATE, RESULTS_DIR
from src.data import resolve_dataset_path, split_labeled
from src.evaluation import compute_metrics
from src.schema import TARGET, validate_frame
from src.training import build_mlp_pipeline


def group(target):
    n, k = len(target), int(target.sum())
    p, z = k / n, 1.96
    center = p + z**2 / (2 * n)
    radius = z * sqrt(p * (1 - p) / n + z**2 / (4 * n * n))
    bounds = [(center + d) / (1 + z**2 / n) for d in (-radius, radius)]
    return {"count": n, "defaults": k, "wilson95": bounds}


def deciles(frame, key):
    codes, edges = pd.qcut(
        frame[key], 10, labels=False, retbins=True, duplicates="drop"
    )
    return {
        "missing": int(codes.isna().sum()),
        "bins": [
            dict(
                low=round(lo, 8),
                high=round(hi, 8),
                **group(frame.loc[codes == i, TARGET]),
            )
            for i, (lo, hi) in enumerate(itertools.pairwise(edges))
        ],
    }


def numeric_series(train, key):
    missing = train[key].isna()
    if train[key].nunique() <= 15:
        series = {
            "grouping": "values",
            "missing": int(missing.sum()),
            "bins": [
                {"low": float(value), "high": float(value), **group(target)}
                for value, target in train.groupby(key, sort=True)[TARGET]
            ],
        }
    else:
        series = {"grouping": "deciles", **deciles(train, key)}
    series["missing_defaults"] = int(train.loc[missing, TARGET].sum())
    return series


def exploration(train):
    info = dict(
        **group(train[TARGET]),
        grouping="Observed deciles, right closed, first includes minimum",
    )
    for key in ("credit_score", "debt_to_income_pct"):
        info[key] = deciles(train, key)
    for key in MISSING_FIELDS:
        missing = train[key].isna()
        info[key] = {
            "missing": group(train.loc[missing, TARGET]),
            "observed": group(train.loc[~missing, TARGET]),
        }
    info["additional"] = {key: numeric_series(train, key) for key in EXTRA_FEATURES}
    return info


def coordinates(x, y):
    # Retain both sides of sharp turns, discarding sub-pixel changes on a 500px chart.
    points = np.column_stack((x, y))
    keep = [0]
    for i in range(1, len(points) - 1):
        if np.max(np.abs(points[i] - points[keep[-1]])) >= 0.002:
            keep.append(i)
    return points[[*keep, len(points) - 1]].round(7).tolist()


def evaluate(train, test):
    x, y = train.drop(columns=TARGET), train[TARGET]
    xt, yt = test.drop(columns=TARGET), test[TARGET].to_numpy()
    mlp = build_mlp_pipeline().fit(x, y)
    flags = mlp[0].transform(xt)
    # Notebook 3c uses 350 trees. The report lists 500, which fails metric parity.
    forest = RandomForestClassifier(
        n_estimators=350,
        max_depth=12,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=RANDOM_STATE,
    )
    forest.fit(mlp[0].transform(x), y)
    curves = {}
    for slug, model, inputs in [
        ("neural_network", mlp, xt),
        ("random_forest", forest, flags),
    ]:
        saved = json.loads((RESULTS_DIR / "metrics" / f"{slug}.json").read_text())
        threshold = saved["best_threshold"]
        scores = model.predict_proba(inputs)[:, 1]
        metrics = compute_metrics(yt, scores, threshold)
        for key, value in metrics.items():
            expected = saved["test_at_opt"][key]
            if not np.isclose(value, expected, atol=1e-10, rtol=0):
                raise ValueError(f"{slug} {key}: {value} differs from {expected}")
        fpr, tpr, _ = roc_curve(yt, scores)
        precision, recall, _ = precision_recall_curve(yt, scores)
        curves[slug] = {
            "threshold": threshold,
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "roc": coordinates(fpr, tpr),
            "pr": coordinates(recall[::-1], precision[::-1]),
        }
        if slug == "neural_network":
            predicted = scores >= threshold
            tn, fp, fn, tp = map(int, confusion_matrix(yt, predicted).ravel())
            bands = []
            for low, high in [(0, 5), (6, 7), (8, 14)]:
                mask = flags.total_risk_points.between(low, high).to_numpy()
                bands.append(
                    {
                        "band": f"{low}–{high}",
                        "count": int(mask.sum()),
                        "fp": int((mask & predicted & (yt == 0)).sum()),
                        "fn": int((mask & ~predicted & (yt == 1)).sum()),
                    }
                )
            evaluation = {
                "count": len(yt),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "bands": bands,
            }
    return dict(**evaluation, curves=curves, forest_trees=forest.n_estimators)


def main():
    path = resolve_dataset_path(None, DEFAULT_LABELED_PATH, True)
    data = pd.read_csv(path)
    if (sha256(path.read_bytes()).hexdigest(), len(data)) != ORIGINAL_DATASET:
        raise ValueError("Expected the original labeled CSV")
    train, test = split_labeled(data)
    payload = {
        "version": 1,
        "seed": RANDOM_STATE,
        "split": "stratified 80/20",
        "exploration": exploration(train),
        "evaluation": evaluate(
            validate_frame(train, labeled=True), validate_frame(test, labeled=True)
        ),
    }
    Exploration.model_validate(payload["exploration"])
    Evaluation.model_validate(payload["evaluation"])
    output = RESULTS_DIR / "insights.json"
    output.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
    print(output, output.stat().st_size)


if __name__ == "__main__":
    main()
