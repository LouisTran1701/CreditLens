import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from api.diagnostics import Evaluation, Exploration
from src.config import BASE_DIR

EXAMPLE = json.loads((BASE_DIR / "examples/application.json").read_text())


class Loan(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", json_schema_extra={"examples": [EXAMPLE]}
    )
    loan_amount: FiniteFloat
    credit_score: FiniteFloat
    debt_to_income_pct: FiniteFloat
    years_employed: FiniteFloat | None
    num_prev_loans: FiniteFloat
    loan_duration_months: FiniteFloat
    income: FiniteFloat | None
    account_balance: FiniteFloat | None


class Batch(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "loans": [EXAMPLE, dict(EXAMPLE, debt_to_income_pct=25)],
                    "indicators": True,
                }
            ]
        },
    )
    loans: list[Loan] = Field(min_length=1, max_length=5000)
    indicators: bool = False


class Version(BaseModel):
    version: str
    threshold: float


class ModelInfo(Version):
    name: str
    source: str
    rows: int


class Prediction(BaseModel):
    score: float = Field(ge=0, le=1)
    label: Literal[0, 1]
    missing: list[str]
    indicators: list[str] | None


class SingleResult(Version, Prediction):
    pass


class BatchResult(Version):
    results: list[Prediction]


class Metrics(BaseModel):
    name: str
    accuracy: float
    f1: float
    roc_auc: float
    pr_auc: float


class Benchmark(BaseModel):
    source: str
    models: list[Metrics]
    comparison: list[dict[str, str | float]]
    exploration: Exploration | None = None
    evaluation: Evaluation | None = None
