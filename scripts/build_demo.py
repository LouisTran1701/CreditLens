"""Export only aggregate research and predictions for the bundled fictional examples."""

import csv
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

from api.main import EXAMPLE, load_model, predict, research
from api.schemas import Loan
from src.config import BASE_DIR, DEFAULT_ARTIFACT_PATH
from src.schema import FEATURES

OUTPUT = BASE_DIR / "frontend/src/generated"
PRESETS = [
    EXAMPLE,
    {
        "loan_amount": 8859.15,
        "credit_score": 683,
        "debt_to_income_pct": 10.8,
        "years_employed": 24,
        "num_prev_loans": 1,
        "loan_duration_months": 18,
        "income": 42141.28,
        "account_balance": 9028.83,
    },
    {
        "loan_amount": 168150.46,
        "credit_score": 497,
        "debt_to_income_pct": 69.2,
        "years_employed": 6,
        "num_prev_loans": 10,
        "loan_duration_months": 36,
        "income": 143185.13,
        "account_balance": 28636.39,
    },
]
SCENARIO = dict(EXAMPLE, debt_to_income_pct=25)


def snapshots():
    benchmark = research()
    if (
        not benchmark.exploration
        or not benchmark.evaluation
        or len(benchmark.models) != 10
    ):
        raise ValueError("Incomplete research results")
    bundle, info = load_model(DEFAULT_ARTIFACT_PATH)
    sample = BASE_DIR / "examples/synthetic/predict.csv"
    with sample.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 250 or any(
        r["row ID"] != f"SYN-{i:05d}" for i, r in enumerate(rows, 1)
    ):
        raise ValueError("Expected the 250 bundled synthetic examples")
    portfolio = [
        Loan(**{k: float(row[k]) if row[k] else None for k in FEATURES}) for row in rows
    ]
    demos = [Loan(**loan) for loan in [*PRESETS, SCENARIO]]

    def results(loans):
        return [item.model_dump() for item in predict(bundle, loans, True)]

    return {
        "research": benchmark.model_dump(mode="json", exclude_none=True),
        "demo": {
            "info": info.model_dump(),
            "presets": PRESETS,
            "scenario": SCENARIO,
            "results": results(demos),
        },
        "portfolio": {
            "sample_sha256": sha256(sample.read_bytes()).hexdigest(),
            "version": info.version,
            "threshold": info.threshold,
            "results": results(portfolio),
        },
    }


def write(directory: Path = OUTPUT):
    directory.mkdir(exist_ok=True)
    for name, data in snapshots().items():
        (directory / f"{name}.json").write_text(
            json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
            + "\n"
        )
    # Keep the Vercel build independent of files outside frontend/.
    copyfile(BASE_DIR / "examples/synthetic/predict.csv", directory / "predict.csv")
    copyfile(BASE_DIR / "docs/images/simulator.png", directory / "preview.png")


if __name__ == "__main__":
    write()
