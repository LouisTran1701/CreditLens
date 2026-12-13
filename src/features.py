"""Supervised loan risk indicators shared by training and batch scoring."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import RANDOM_STATE


def loan_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    """Group seven loan measurements on fixed grids before learning risk cutoffs."""
    loan = frame["loan_amount"]
    return pd.DataFrame({
        "credit_score": np.floor(frame["credit_score"] / 10),
        "debt_to_income_pct": np.ceil(frame["debt_to_income_pct"] / 5),
        "years_employed": np.floor(frame["years_employed"]),
        "num_prev_loans": frame["num_prev_loans"],
        "loan_duration_months": frame["loan_duration_months"],
        "loan_to_income": np.floor(10 * loan.div(frame["income"].replace(0, np.nan))),
        "loan_to_balance": np.floor(2 * loan.div(frame["account_balance"].replace(0, np.nan))),
    })


def fit_risk_cutoffs(measurements: pd.DataFrame, y) -> dict[str, list[float]]:
    """Learn up to two cutoffs per measurement from the training partition."""
    from lightgbm import LGBMClassifier

    stumps = LGBMClassifier(
        num_leaves=2, max_depth=1, learning_rate=0.1, n_estimators=380,
        n_jobs=2, verbosity=-1, random_state=RANDOM_STATE,
    ).fit(measurements, y)
    gains = {column: Counter() for column in measurements}
    for tree in stumps.booster_.dump_model()["tree_info"]:
        root = tree["tree_structure"]
        if "split_feature" in root:
            column = measurements.columns[root["split_feature"]]
            gains[column][root["threshold"]] += root["split_gain"]
    return {col: sorted(cut for cut, _ in gain.most_common(2)) for col, gain in gains.items()}


def risk_indicators(
    measurements: pd.DataFrame,
    cutoffs: dict[str, list[float]],
    include_counters: bool = True,
) -> pd.DataFrame:
    """Build fold-safe binary risk indicators (17 cols) plus optional aggregate risk counters (19 cols)."""
    columns = {
        f"risk_{col}_above_{cut:.6g}": measurements[col].gt(cut)
        for col, cuts in cutoffs.items() for cut in cuts
    }
    for col in ["years_employed", "loan_to_income", "loan_to_balance"]:
        columns[f"risk_{col}_missing"] = measurements[col].isna()

    out = pd.DataFrame(columns, index=measurements.index).astype(np.uint8)
    if not include_counters:
        return out

    c_cs1, c_cs2 = cutoffs["credit_score"]
    c_dti1, c_dti2 = cutoffs["debt_to_income_pct"]
    c_emp1, c_emp2 = cutoffs["years_employed"]
    c_npl1, c_npl2 = cutoffs["num_prev_loans"]
    c_dur1, c_dur2 = cutoffs["loan_duration_months"]
    c_lti1, c_lti2 = cutoffs["loan_to_income"]
    c_ltb1, c_ltb2 = cutoffs["loan_to_balance"]

    low_cs = measurements["credit_score"].le(c_cs1).fillna(False)
    mid_cs = (measurements["credit_score"].gt(c_cs1) & measurements["credit_score"].le(c_cs2)).fillna(False)
    elev_dti = measurements["debt_to_income_pct"].gt(c_dti1).fillna(False)
    high_dti = measurements["debt_to_income_pct"].gt(c_dti2).fillna(False)
    short_emp = measurements["years_employed"].le(c_emp1).fillna(False)
    mid_emp = (measurements["years_employed"].gt(c_emp1) & measurements["years_employed"].le(c_emp2)).fillna(False)
    elev_npl = measurements["num_prev_loans"].gt(c_npl1).fillna(False)
    high_npl = measurements["num_prev_loans"].gt(c_npl2).fillna(False)
    elev_dur = measurements["loan_duration_months"].gt(c_dur1).fillna(False)
    high_dur = measurements["loan_duration_months"].gt(c_dur2).fillna(False)
    elev_lti = measurements["loan_to_income"].gt(c_lti1).fillna(False)
    high_lti = measurements["loan_to_income"].gt(c_lti2).fillna(False)
    elev_ltb = measurements["loan_to_balance"].gt(c_ltb1).fillna(False)
    high_ltb = measurements["loan_to_balance"].gt(c_ltb2).fillna(False)

    out["severe_risk_count"] = (
        low_cs.astype(int) + high_dti.astype(int) + short_emp.astype(int)
        + high_npl.astype(int) + high_dur.astype(int) + high_lti.astype(int) + high_ltb.astype(int)
    ).astype(np.uint8)
    out["total_risk_points"] = (
        2 * low_cs.astype(int) + mid_cs.astype(int)
        + elev_dti.astype(int) + high_dti.astype(int)
        + 2 * short_emp.astype(int) + mid_emp.astype(int)
        + elev_npl.astype(int) + high_npl.astype(int)
        + elev_dur.astype(int) + high_dur.astype(int)
        + elev_lti.astype(int) + high_lti.astype(int)
        + elev_ltb.astype(int) + high_ltb.astype(int)
    ).astype(np.uint8)
    return out


class RiskIndicatorsTransformer(BaseEstimator, TransformerMixin):
    """Fold-safe scikit-learn transformer for the supervised `risk_indicators_19` feature set.

    Learns up to two risk cutoffs per gridded loan measurement strictly on training data in
    `fit()`, and transforms any DataFrame using those learned cutoffs in `transform()`.
    """

    def __init__(self, include_counters: bool = True) -> None:
        self.include_counters = include_counters

    def fit(self, X: pd.DataFrame, y) -> RiskIndicatorsTransformer:
        measures = loan_measurements(X)
        self.cutoffs_ = fit_risk_cutoffs(measures, y)
        if self.include_counters:
            insufficient = [name for name, cuts in self.cutoffs_.items() if len(cuts) != 2]
            if insufficient:
                raise ValueError(
                    "risk_indicators_19 requires two learned cutoffs per measurement. "
                    f"Insufficient splits for {', '.join(insufficient)}. Check training size and variation."
                )
        sample = risk_indicators(
            measures.iloc[:1], self.cutoffs_, include_counters=self.include_counters
        )
        self.feature_names_out_ = list(sample.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "cutoffs_"):
            raise RuntimeError("RiskIndicatorsTransformer must be fitted before calling transform.")
        measures = loan_measurements(X)
        return risk_indicators(measures, self.cutoffs_, include_counters=self.include_counters)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("RiskIndicatorsTransformer must be fitted before calling get_feature_names_out.")
        return np.asarray(self.feature_names_out_, dtype=object)
