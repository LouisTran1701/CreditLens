"""Load a trained MLP and score raw loan records."""
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from .config import DEFAULT_ARTIFACT_PATH
from .schema import validate_frame


def load_artifact(artifact_path: Path = DEFAULT_ARTIFACT_PATH) -> dict[str, Any]:
    """Load a saved MLP pipeline bundle from disk."""
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `uv run python main.py train` first."
        )
    return joblib.load(path)


def predict_dataframe(
    df: pd.DataFrame,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Run inference on a raw loan DataFrame and return probabilities and binary predictions."""
    bundle = load_artifact(artifact_path)
    pipe: Pipeline = bundle["pipeline"]
    t = float(bundle["threshold"] if threshold is None else threshold)

    if not 0 <= t <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    probs = pipe.predict_proba(validate_frame(df))[:, 1]
    preds = (probs >= t).astype(int)

    out = pd.DataFrame(
        {
            "default_probability": probs,
            "Predicted-Loan-Default": preds,
        },
        index=df.index,
    )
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
