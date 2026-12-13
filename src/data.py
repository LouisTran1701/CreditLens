"""Resolve input files, split labeled data and export batch predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DATA_DIR, DEFAULT_LABELED_PATH, DEFAULT_UNLABELED_PATH,
    HOLDOUT_SIZE, RANDOM_STATE, RESULTS_DIR,
)
from .schema import TARGET


def resolve_dataset_path(
    explicit_path: Path | None,
    default_path: Path,
    require_target: bool,
) -> Path:
    """Resolve a dataset CSV path from an explicit path, default filename, or data/ discovery."""
    if explicit_path is not None:
        return Path(explicit_path)
    if default_path.exists():
        return default_path
    if DATA_DIR.exists():
        for candidate in sorted(DATA_DIR.glob("*.csv")):
            cols = set(pd.read_csv(candidate, nrows=0).columns)
            if require_target and TARGET in cols:
                return candidate
            if not require_target and TARGET not in cols and "credit_score" in cols:
                return candidate
    raise FileNotFoundError(
        f"Dataset not found at {default_path}. Pass an explicit path or place the CSV in {DATA_DIR}."
    )


def load_datasets(
    labeled_path: Path | None = None,
    unlabeled_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Load labeled data, optional unlabeled data, and the 80/20 stratified train/test split."""
    resolved_labeled = resolve_dataset_path(labeled_path, DEFAULT_LABELED_PATH, require_target=True)
    df_raw = pd.read_csv(resolved_labeled)

    df_unlabeled: pd.DataFrame | None = None
    try:
        resolved_unlabeled = resolve_dataset_path(
            unlabeled_path, DEFAULT_UNLABELED_PATH, require_target=False
        )
        df_unlabeled = pd.read_csv(resolved_unlabeled)
    except FileNotFoundError:
        if unlabeled_path is not None:
            raise

    train_df, test_df = split_labeled(df_raw)
    return df_raw, train_df, test_df, df_unlabeled


def split_labeled(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df_raw,
        test_size=HOLDOUT_SIZE,
        random_state=RANDOM_STATE,
        stratify=df_raw[TARGET],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return train_df, test_df



def save_predictions(
    y_prob_unknown: np.ndarray,
    threshold: float,
    model_slug: str,
    results_dir: Path = RESULTS_DIR,
    row_ids: pd.Series | list[str] | None = None,
) -> Path:
    """Validate and export `<model_slug>_predictions.csv`."""
    results_dir.mkdir(parents=True, exist_ok=True)
    preds = (np.asarray(y_prob_unknown) >= threshold).astype(int)
    ids = [f"Row{i}" for i in range(len(preds))] if row_ids is None else list(row_ids)

    if len(preds) != len(ids):
        raise ValueError(f"Expected {len(ids)} predictions, got {len(preds)}")

    sub = pd.DataFrame(
        {
            "row ID": ids,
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
