"""Reproduce notebook 2 cutoffs and report Figure 15a without the serving artifact."""

import json
from hashlib import sha256

import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import BASE_DIR, DEFAULT_LABELED_PATH, ORIGINAL_DATASET, RANDOM_STATE
from src.data import resolve_dataset_path, split_labeled
from src.schema import TARGET, validate_frame
from src.training import build_mlp_pipeline


def main():
    path = resolve_dataset_path(None, DEFAULT_LABELED_PATH, True)
    frame = pd.read_csv(path)
    if (sha256(path.read_bytes()).hexdigest(), len(frame)) != ORIGINAL_DATASET:
        raise ValueError("Expected original training data")
    train, test = split_labeled(validate_frame(frame, labeled=True))
    pipe = build_mlp_pipeline().fit(train.drop(columns=TARGET), train[TARGET])
    flags = pipe[0].transform(test.drop(columns=TARGET))
    # Figure 15a uses the classifier's default decision rule for accuracy.
    repeats = 20
    result = permutation_importance(
        pipe[1:],
        flags,
        test[TARGET],
        scoring="accuracy",
        n_repeats=repeats,
        random_state=RANDOM_STATE,
    )
    evidence = {
        "cutoffs": [round(c, 6) for c in pipe[0].cutoffs_["credit_score"]],
        "repeats": repeats,
        "importance": [
            {
                "feature": flags.columns[i],
                "drop": round(float(result.importances_mean[i]) * 100, 6),
                "sd": round(float(result.importances_std[i]) * 100, 6),
            }
            for i in result.importances_mean.argsort()[::-1][:10]
        ],
    }
    (BASE_DIR / "frontend/src/featureEvidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
