"""Raw inputs shared by MLP training and scoring."""
import numpy as np
import pandas as pd

TARGET = "loan_default"
FEATURES = [
    "loan_amount", "credit_score", "debt_to_income_pct", "years_employed",
    "num_prev_loans", "loan_duration_months", "income", "account_balance",
]
NULLABLE = {"years_employed", "income", "account_balance"}


def validate_frame(frame: pd.DataFrame, *, labeled: bool = False) -> pd.DataFrame:
    """Select the model columns and normalize numeric inputs without mutating the caller."""
    columns = FEATURES + ([TARGET] if labeled else [])
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected nonempty data with unique column names")
    result = frame[columns].copy()
    for name in columns:
        try:
            values = pd.to_numeric(result[name], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if np.isinf(values).any() or (name not in NULLABLE and values.isna().any()):
            raise ValueError(f"Invalid missing or infinite value in {name}")
        result[name] = values
    if labeled:
        if set(result[TARGET]) != {0, 1}:
            raise ValueError(f"{TARGET} must contain both 0 and 1 and no other labels")
        result[TARGET] = result[TARGET].astype(int)
    return result
