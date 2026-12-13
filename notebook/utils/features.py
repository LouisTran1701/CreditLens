"""EDA-driven feature engineering and preprocessing utilities for loan default prediction.

The original feature modes follow findings in `1_eda_preprocessing.ipynb`:
- Section 2.2: Synthetic anomaly flag (`years_employed > age`) & `application_date` drop.
- Section 5.1–5.3: Informative missingness flags (`account_balance_isna`, `years_employed_isna`, etc.) & imputation diagnostics.
- Section 6.1/6.2: Heavy right-tail financial distributions handled via QuantileTransformer
  for linear/distance/margin/neural models rather than outlier removal.
- Section 7.1: Non-linear threshold indicators (`credit_score`, `debt_to_income_pct`,
  `years_employed`, `num_prev_loans`, `loan_duration_months`) and zero-signal pruning.
- Section 7.2/7.3: Collinear noise exclusion (`monthly_expenses`, `expense_to_income`) and
  compact categorical selection for distance-sensitive models.
- Section 8.1 (EDA) & Sections 1–2 (FE): Domain ratios & differences (`balance_minus_loan`, `loan_to_balance`,
  `loan_to_income`, etc.) and TreeSHAP interaction terms (`2_feature_engineering.ipynb`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

from src.config import RANDOM_STATE
from src.schema import TARGET

ALL_MISSING_COLS = [
    "education_level",
    "marital_status",
    "monthly_expenses",
    "years_employed",
    "account_balance",
    "income",
    "num_dependents",
]

NUMERIC_MISSING_COLS = [
    "account_balance",
    "years_employed",
    "income",
    "monthly_expenses",
    "num_dependents",
]

ALL_CAT_COLS = [
    "gender",
    "employment_status",
    "education_level",
    "loan_purpose",
    "region",
    "marital_status",
]

# Section 2 (FE - TreeSHAP): Only employment_status and education_level show meaningful Num x Cat moderation.
MODERATION_CAT_COLS = ["employment_status", "education_level"]

# Section 7.1 & 7.3: Negligible univariate signal or high collinearity with income (r=0.90).
NOISE_NUMERIC_COLS = ["age", "num_dependents", "application_year", "monthly_expenses"]


def _add_missingness_features(x: pd.DataFrame, cols: list[str]) -> None:
    """Add binary missingness flags before imputation (Section 5.2–5.3)."""
    for col in cols:
        x[f"{col}_isna"] = x[col].isna().astype(np.int8)
    x["missing_count"] = x[ALL_MISSING_COLS].isna().sum(axis=1).astype(np.int8)


def _add_domain_financial_features(x: pd.DataFrame, include_extended: bool = True) -> None:
    """Add validated domain ratios & same-unit dollar differences (2_feature_engineering.ipynb, Section 1).

    Excludes `expense_to_income` (AUC=0.5065, Mann-Whitney p=0.2025).
    """
    x["balance_minus_loan"] = x["account_balance"] - x["loan_amount"]
    x["loan_to_balance"] = x["loan_amount"] / (x["account_balance"] + 1.0)
    x["loan_to_income"] = x["loan_amount"] / x["income"]
    x["income_minus_loan"] = x["income"] - x["loan_amount"]
    x["est_monthly_payment"] = x["loan_amount"] / x["loan_duration_months"]
    x["payment_to_income"] = x["est_monthly_payment"] / (x["income"] / 12.0)
    x["net_income_proxy"] = x["income"] - x["monthly_expenses"]

    if include_extended:
        x["payment_to_balance"] = x["est_monthly_payment"] / (x["account_balance"] + 1.0)
        x["loan_to_net_income"] = x["loan_amount"] / (x["net_income_proxy"] + 1.0)


def _add_threshold_and_interaction_features(x: pd.DataFrame) -> None:
    """Add non-linear regime indicators & TreeSHAP interaction terms (EDA Section 7.1/8.1 & FE Section 2)."""
    # Credit score 3-tier step function (<=575 high, 575-650 mid, >650 low)
    x["credit_le_575"] = (x["credit_score"] <= 575).astype(np.int8)
    x["credit_mid_575_650"] = ((x["credit_score"] > 575) & (x["credit_score"] <= 650)).astype(np.int8)
    x["credit_gt_650"] = (x["credit_score"] > 650).astype(np.int8)

    # Sharp breakpoints from EDA Sections 7.1 & 8.1
    x["dti_gt_36_2"] = (x["debt_to_income_pct"] > 36.2).astype(np.int8)
    x["dti_gt_39"] = (x["debt_to_income_pct"] > 39.0).astype(np.int8)
    x["emp_le_1_8"] = (x["years_employed"] <= 1.8).astype(np.int8)
    x["prev_loans_ge_6"] = (x["num_prev_loans"] >= 6).astype(np.int8)
    x["duration_ge_60"] = (x["loan_duration_months"] >= 60).astype(np.int8)

    x["risk_flag_count"] = (
        x["credit_le_575"]
        + x["dti_gt_36_2"]
        + x["emp_le_1_8"]
        + x["prev_loans_ge_6"]
        + x["duration_ge_60"]
    ).astype(np.int8)

    # Section 2.2 domain consistency anomaly flag
    x["years_employed_gt_age"] = (
        x["years_employed"].notna() & (x["years_employed"] > x["age"])
    ).astype(np.int8)

    # Top TreeSHAP & moderation interactions (EDA Section 8.1 & FE Section 2)
    x["dti_over_credit"] = x["debt_to_income_pct"] / (x["credit_score"] + 1.0)
    x["credit_x_dti"] = x["credit_score"] * x["debt_to_income_pct"]
    x["credit_x_emp"] = x["credit_score"] * x["years_employed"]
    x["mid_credit_high_dti"] = (
        (x["credit_score"] > 575) & (x["credit_score"] <= 650) & (x["debt_to_income_pct"] > 39.0)
    ).astype(np.int8)
    x["low_credit_high_dti"] = (
        (x["credit_score"] <= 575) & (x["debt_to_income_pct"] > 39.0)
    ).astype(np.int8)
    x["mid_credit_new_emp"] = (
        (x["credit_score"] > 575) & (x["credit_score"] <= 650) & (x["years_employed"] <= 1.8)
    ).astype(np.int8)
    x["unemployed_high_prev_loans"] = (
        (x["employment_status"] == "Unemployed") & (x["num_prev_loans"] >= 6)
    ).astype(np.int8)
    x["dti_x_log_loan_to_bal"] = x["debt_to_income_pct"] * np.log1p(
        np.clip(x["loan_to_balance"], 0.0, None)
    )


def build_features(
    df: pd.DataFrame,
    mode: str = "tree",
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Construct EDA-driven features tailored to model family.

    Modes:
    - ``"tree"``: Full GBDT/tree set keeping native NaNs, all domain ratios/differences,
      missingness flags, threshold/interaction flags, and all 6 categoricals filled with ``"Missing"``.
    - ``"tree_pruned"``: Missingness flags + domain financial ratios/differences on native NaNs,
      pruning zero-signal/collinear numeric columns (`age`, `num_dependents`, `application_year`,
      `monthly_expenses`) and redundant binary threshold flags (best Accuracy for LightGBM).
    - ``"nontree_compact"``: Tailored for distance, linear, margin, and neural models
      (KNN, SVM, LogisticRegression, MLP, DecisionTree). Adds threshold/interaction terms
      and prunes uninformative noise columns + low-signal categoricals.
    - ``"nontree_full"``: Same engineered features as ``"nontree_compact"`` but retains
      all 6 categoricals.
    """
    if mode not in {"tree", "tree_pruned", "nontree_compact", "nontree_full"}:
        raise ValueError(f"Unsupported feature mode: {mode}")

    x = df.drop(columns=[c for c in [TARGET] if c in df.columns]).copy()

    if mode == "tree":
        _add_missingness_features(x, ALL_MISSING_COLS)
        _add_domain_financial_features(x, include_extended=True)
        _add_threshold_and_interaction_features(x)
        x = x.drop(columns=["application_date"])
        cat_cols = list(ALL_CAT_COLS)
    elif mode == "tree_pruned":
        _add_missingness_features(x, ALL_MISSING_COLS)
        _add_domain_financial_features(x, include_extended=True)
        x = x.drop(columns=["application_date"] + NOISE_NUMERIC_COLS)
        cat_cols = list(ALL_CAT_COLS)
    else:
        _add_missingness_features(x, NUMERIC_MISSING_COLS)
        _add_domain_financial_features(x, include_extended=True)
        _add_threshold_and_interaction_features(x)

        drop_cols = ["application_date"] + NOISE_NUMERIC_COLS
        if mode == "nontree_compact":
            drop_cols += [c for c in ALL_CAT_COLS if c not in MODERATION_CAT_COLS]
            cat_cols = list(MODERATION_CAT_COLS)
        else:
            cat_cols = list(ALL_CAT_COLS)
        x = x.drop(columns=[c for c in drop_cols if c in x.columns])

    for col in cat_cols:
        x[col] = x[col].fillna("Missing").astype(str)

    num_cols = [c for c in x.columns if c not in cat_cols]
    return x, num_cols, cat_cols


def make_sklearn_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a fold-safe ColumnTransformer for scikit-learn estimators.

    When ``scale_numeric=True`` (for KNN, SVM, MLP, LogisticRegression), applies median
    imputation -> QuantileTransformer(normal) -> StandardScaler to handle severe
    right-skewness (`skew > 8`) without discarding heavy-tail financial records.
    """
    if scale_numeric:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "quantile",
                    QuantileTransformer(
                        n_quantiles=1000,
                        output_distribution="normal",
                        random_state=RANDOM_STATE,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
