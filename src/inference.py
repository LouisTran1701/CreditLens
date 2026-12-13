"""Load a trained MLP and score raw loan records."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from .config import DEFAULT_ARTIFACT_PATH, ORIGINAL_DATASET
from .schema import validate_frame


def load_artifact(artifact_path: Path = DEFAULT_ARTIFACT_PATH) -> dict[str, Any]:
    """Load a saved MLP pipeline bundle from disk."""
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `uv run python main.py train` first."
        )
    bundle = joblib.load(path)
    if path.resolve() == DEFAULT_ARTIFACT_PATH.resolve():
        verify_source(bundle)
    return bundle


def verify_source(bundle: dict[str, Any]) -> None:
    meta = bundle.get("metadata", {})
    if (meta.get("dataset_sha256"), meta.get("rows")) != ORIGINAL_DATASET:
        raise ValueError(
            "Expected an MLP refit on the original 20,000 loans. "
            "Rebuild with main.py train using the original labeled CSV."
        )


def predict_dataframe(
    df: pd.DataFrame,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Run inference on a raw loan DataFrame and return probabilities and binary predictions."""
    bundle = load_artifact(artifact_path)
    return score_loaded(df, bundle, threshold)


def score_loaded(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    threshold: float | None = None,
    *,
    indicators: bool = False,
) -> pd.DataFrame:
    """Score with the fitted bundle. Optionally retain unscaled active flags."""
    pipe: Pipeline = bundle["pipeline"]
    t = float(bundle["threshold"] if threshold is None else threshold)

    if not 0 <= t <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    inputs = validate_frame(df)
    if indicators:
        flags = pipe[0].transform(inputs)
        probs = pipe[1:].predict_proba(flags)[:, 1]
    else:
        probs = pipe.predict_proba(inputs)[:, 1]
    preds = (probs >= t).astype(int)

    out = pd.DataFrame(
        {
            "default_probability": probs,
            "Predicted-Loan-Default": preds,
        },
        index=df.index,
    )
    if indicators:
        binary = flags.filter(regex="^risk_")
        out["indicators"] = [
            list(binary.columns[row.astype(bool)]) for row in binary.to_numpy()
        ]
    if "row ID" in df.columns:
        out.insert(0, "row ID", df["row ID"].values)
    return out


def predict_csv(
    input_path: Path,
    output_path: Path,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    threshold: float | None = None,
) -> Path:
    """Load a raw CSV file, run MLP inference, and write predictions to `output_path`."""
    df = pd.read_csv(input_path, dtype={"row ID": str})
    out = predict_dataframe(df, artifact_path=artifact_path, threshold=threshold)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return output_path
