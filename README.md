# Loan Default Prediction

An end-to-end tabular machine learning pipeline for **loan default risk prediction**, featuring EDA-driven feature engineering, fold-safe supervised risk cutoffs, and a systematic benchmark across **10 classification models** evaluated with Stratified 5-Fold Cross-Validation and F1-optimized decision thresholds.

![Pipeline Workflow](report/figures/fig0_pipeline_workflow.png)

## Key Highlights

- **Informative Missingness & Anomaly Detection:** Identified domain-meaningful missingness patterns (`account_balance`, `years_employed`, `income`) and synthetic anomalies (`years_employed > age`) during EDA, encoding them as explicit binary indicators.
- **Fold-Safe Risk Cutoffs (`risk_indicators_19`):** Learned supervised threshold cutoffs on 7 gridded loan measurements (`credit_score`, `debt_to_income_pct`, `years_employed`, `num_prev_loans`, `loan_duration_months`, `loan_to_income`, `loan_to_balance`) strictly inside training folds to prevent data leakage.
- **Significant Gain Over Raw Features:** Adding `risk_indicators_19` boosted holdout test accuracy across all evaluated models — for example, lifting the **Neural Network (MLP)** from **0.8290 → 0.8830** (+216 additional correct predictions on the 4,000-row holdout set).
- **Comprehensive 10-Model Benchmark:** Evaluated linear, distance-based, margin-based, bagging, boosting, and neural architectures on identical 80/20 stratified splits (`random_state=42`).

## Model Benchmark (Holdout Test Set)

All models below are evaluated on the 20% stratified holdout set (4,000 samples) using out-of-fold F1-optimized probability thresholds:

| Model | Feature Mode | Best Threshold | ROC-AUC | PR-AUC | F1 | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Neural Network (MLP)** | `risk_indicators_19` | 0.54 | **0.8753** | 0.8146 | **0.8438** | **0.8830** |
| **Decision Tree** | `risk_indicators_19` | 0.51 | 0.8717 | 0.8124 | 0.8300 | 0.8715 |
| **Logistic Regression** | `risk_indicators_19` | 0.47 | 0.8711 | 0.8183 | 0.8261 | 0.8682 |
| **AdaBoost** | `risk_indicators_19` | 0.49 | 0.8697 | 0.8125 | 0.8132 | 0.8600 |
| **Support Vector Machine (SVM)** | `risk_indicators_19` | 0.43 | 0.8692 | 0.8112 | 0.8271 | 0.8692 |
| **CatBoost** | `risk_indicators_19` | 0.47 | 0.8689 | 0.8168 | 0.8386 | 0.8788 |
| **XGBoost** | `risk_indicators_19` | 0.49 | 0.8687 | 0.8169 | 0.8364 | 0.8780 |
| **Random Forest** | `risk_indicators_19` | 0.44 | 0.8683 | 0.8120 | 0.8390 | 0.8790 |
| **LightGBM** | `risk_indicators_19` | 0.47 | 0.8679 | **0.8188** | 0.8354 | 0.8765 |
| **K-Nearest Neighbors (KNN)** | `risk_indicators_19` | 0.43 | 0.8573 | 0.7885 | 0.8256 | 0.8680 |

![Model Comparison](report/figures/fig3_model_comparison.png)

## Project Structure

```text
loan-default-prediction/
├── data/                   # Labeled (20k rows) and unlabeled (15k rows) loan datasets
├── notebook/               # Ordered EDA, feature engineering, per-model, and comparison notebooks
│   ├── 1_eda_preprocessing.ipynb
│   ├── 2_feature_engineering.ipynb
│   ├── 3a–3e_*.ipynb       # Decision Tree, KNN, Random Forest, SVM, Neural Network
│   ├── 4a–4g_*.ipynb       # XGBoost, CatBoost, LightGBM, Logistic Regression, AdaBoost
│   └── 5_model_comparison.ipynb
├── src/                    # Reusable pipeline modules
│   ├── features.py         # EDA-driven feature builders, QuantileTransformer, risk cutoffs
│   ├── eval_utils.py       # Stratified CV splitters, F1 threshold tuning, diagnostics
│   └── tree_refit.py       # Fold-safe risk indicator evaluation across tree models
├── results/
│   ├── metrics/            # Per-model JSON evaluation metrics (OOF & holdout test)
│   ├── refit_comparison.csv
│   └── *_predictions.csv   # Predictions on the 15k unlabeled dataset
├── report/
│   ├── figures/            # EDA, feature ablation, SHAP, and model diagnostic plots
│   ├── latex/              # Full technical report (loan_default_report.tex + assets)
│   ├── generate_eda_fe_figures.py
│   └── generate_report_figures.py
├── main.py                 # CLI summary of benchmark metrics
└── pyproject.toml          # Project dependencies managed with uv
```

## Quick Start

This project uses [`uv`](https://docs.astral.sh/uv/) for fast, reproducible environment management.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/loan-default-prediction.git
cd loan-default-prediction

# 2. Install core dependencies
uv sync

# 3. Print the benchmark summary table
uv run python main.py
```

> **Note:** Running the gradient boosting and SHAP notebooks (`notebook/4a–4c`, `notebook/2_feature_engineering.ipynb`) additionally requires `xgboost`, `lightgbm`, `catboost`, `shap`, and `jupyter`.
