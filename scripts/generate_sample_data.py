"""Generate fictional loan records without reading any source data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "examples" / "synthetic"


def generate(seed=42, train_rows=5000, predict_rows=250):
    rng = np.random.default_rng(seed)
    n = train_rows + predict_rows
    income = rng.lognormal(11, 0.55, n).round(2)
    balance = (income * rng.lognormal(-2, 0.85, n)).round(2)
    loan = (income * rng.uniform(0.05, 1.5, n)).round(2)
    credit = rng.integers(350, 851, n)
    dti = rng.uniform(2, 75, n).round(1)
    employment = rng.integers(0, 26, n)
    previous = rng.integers(0, 13, n)
    term = rng.choice([6, 12, 18, 24, 36, 48, 60, 72], n)

    # Fictional log odds give all seven measurements signal for supervised cutoffs.
    score = (
        -0.9 + (600 - credit) / 180 + (dti - 38) / 30
        + (12 - employment) / 12 + (previous - 6) / 6
        + (term - 36) / 30 + (loan / income - 0.75) * 1.5
        + 0.8 * np.log((loan / balance) / 5)
    )
    frame = pd.DataFrame({
        "loan_amount": loan, "credit_score": credit, "debt_to_income_pct": dti,
        "years_employed": employment.astype(float), "num_prev_loans": previous,
        "loan_duration_months": term, "income": income, "account_balance": balance,
    })
    labels = rng.binomial(1, 1 / (1 + np.exp(-score)))
    for field in ("income", "account_balance", "years_employed"):
        frame.loc[rng.random(n) < 0.07, field] = np.nan
    train = frame.iloc[:train_rows].copy()
    train["loan_default"] = labels[:train_rows]
    predict = frame.iloc[train_rows:].reset_index(drop=True)
    predict.insert(0, "row ID", [f"SYN-{i:05d}" for i in range(1, predict_rows + 1)])
    return train, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    train, predict = generate(seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in [("train", train), ("predict", predict)]:
        path = args.output_dir / f"{name}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        print(f"{path} ({len(frame)} rows)")


if __name__ == "__main__":
    main()
