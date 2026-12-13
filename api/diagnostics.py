"""Typed, aggregate-only payload shared by the offline builder and API."""

import json
from math import isclose
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from src.config import RANDOM_STATE

Rate = Annotated[float, Field(ge=0, le=1)]
Curve = Annotated[list[tuple[Rate, Rate]], Field(min_length=2, max_length=4002)]


class Aggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Group(Aggregate):
    count: PositiveInt
    defaults: NonNegativeInt
    wilson95: tuple[Rate, Rate]

    @model_validator(mode="after")
    def interval(self) -> Self:
        if not self.wilson95[0] <= self.defaults / self.count <= self.wilson95[1]:
            raise ValueError("Invalid interval")
        return self


class Bin(Group):
    low: float
    high: float


class Deciles(Aggregate):
    missing: NonNegativeInt
    bins: list[Bin] = Field(min_length=10, max_length=10)


# Notebook 1, section 7.1. Restrict the API to approved aggregate series.
EXTRA_FEATURES = (
    "age",
    "income",
    "loan_amount",
    "num_dependents",
    "years_employed",
    "account_balance",
    "num_prev_loans",
    "monthly_expenses",
    "application_year",
    "loan_duration_months",
)


class NumericSeries(Aggregate):
    grouping: Literal["values", "deciles"]
    missing: NonNegativeInt
    missing_defaults: NonNegativeInt
    bins: list[Bin] = Field(min_length=1, max_length=15)

    @model_validator(mode="after")
    def validate_bins(self) -> Self:
        if (
            self.missing_defaults > self.missing
            or sum(b.count for b in self.bins) + self.missing != 16000
            or sum(b.defaults for b in self.bins) + self.missing_defaults != 6186
        ):
            raise ValueError("Unexpected numerical feature counts")
        if self.grouping == "values":
            values = [b.low for b in self.bins]
            if values != sorted(set(values)) or any(b.low != b.high for b in self.bins):
                raise ValueError("Expected sorted discrete values")
        elif len(self.bins) != 10 or any(
            b.low >= b.high or (i and self.bins[i - 1].high != b.low)
            for i, b in enumerate(self.bins)
        ):
            raise ValueError("Invalid numerical deciles")
        return self


class Availability(Aggregate):
    missing: Group
    observed: Group


MISSING_FIELDS = (
    "account_balance",
    "years_employed",
    "income",
    "num_dependents",
    "monthly_expenses",
    "education_level",
    "marital_status",
)


class Exploration(Group):
    grouping: Literal["Observed deciles, right closed, first includes minimum"]
    additional: dict[str, NumericSeries] = Field(default_factory=dict)
    credit_score: Deciles
    debt_to_income_pct: Deciles
    account_balance: Availability
    years_employed: Availability
    income: Availability
    num_dependents: Availability
    monthly_expenses: Availability
    education_level: Availability
    marital_status: Availability

    @model_validator(mode="after")
    def totals(self) -> Self:
        if self.additional and set(self.additional) != set(EXTRA_FEATURES):
            raise ValueError("Unexpected numerical feature set")
        if (self.count, self.defaults) != (16000, 6186):
            raise ValueError("Unexpected training split")
        for group in (self.credit_score, self.debt_to_income_pct):
            if group.missing or any(
                b.low >= b.high or (i and group.bins[i - 1].high != b.low)
                for i, b in enumerate(group.bins)
            ):
                raise ValueError("Invalid decile boundaries")
        for rows in (
            self.credit_score.bins,
            self.debt_to_income_pct.bins,
            *(
                (getattr(self, key).missing, getattr(self, key).observed)
                for key in MISSING_FIELDS
            ),
        ):
            if (
                sum(b.count for b in rows) != self.count
                or sum(b.defaults for b in rows) != self.defaults
            ):
                raise ValueError("Training counts differ")
        return self


class Band(Aggregate):
    band: Literal["0–5", "6–7", "8–14"]
    count: PositiveInt
    fp: NonNegativeInt
    fn: NonNegativeInt


class Series(Aggregate):
    threshold: Rate
    roc_auc: Rate
    pr_auc: Rate
    roc: Curve
    pr: Curve


class Curves(Aggregate):
    neural_network: Series
    random_forest: Series


class Evaluation(Aggregate):
    count: Literal[4000]
    threshold: Rate
    tn: NonNegativeInt
    fp: NonNegativeInt
    fn: NonNegativeInt
    tp: NonNegativeInt
    precision: Rate
    recall: Rate
    bands: list[Band]
    curves: Curves
    forest_trees: Literal[350]

    @model_validator(mode="after")
    def report(self) -> Self:
        if (self.tn, self.fp, self.fn, self.tp) != (2268, 185, 283, 1264):
            raise ValueError("Unexpected confusion matrix")
        if [(b.band, b.count, b.fp, b.fn) for b in self.bands] != [
            ("0–5", 2110, 16, 222),
            ("6–7", 1247, 90, 59),
            ("8–14", 643, 79, 2),
        ]:
            raise ValueError("Unexpected error counts")
        if not (
            self.threshold == self.curves.neural_network.threshold == 0.54
            and isclose(self.precision, self.tp / (self.tp + self.fp))
            and isclose(self.recall, self.tp / (self.tp + self.fn))
        ):
            raise ValueError("Invalid evaluation metrics")
        return self


def sections(path: Path, records: dict) -> dict:
    """Independently omit invalid optional sections without losing the leaderboard."""
    try:
        raw = json.loads(path.read_text())
    except OSError, ValueError:
        return {}
    if (
        not isinstance(raw, dict)
        or raw.get("version") != 1
        or raw.get("seed") != RANDOM_STATE
        or raw.get("split") != "stratified 80/20"
    ):
        return {}
    out = {}
    try:
        out["exploration"] = Exploration.model_validate(raw.get("exploration"))
    except ValueError:
        pass
    try:
        evaluation = Evaluation.model_validate(raw.get("evaluation"))
        for key, series in evaluation.curves:
            record = records[key]
            if series.threshold != record["best_threshold"] or any(
                not isclose(getattr(series, m), record["test_at_opt"][m])
                for m in ("roc_auc", "pr_auc")
            ):
                return out
        out["evaluation"] = evaluation
    except ValueError, KeyError:
        pass
    return out
