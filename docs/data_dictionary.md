# CreditLens data dictionary

Each row represents one loan. The MLP accepts eight raw inputs in any order. Training adds a binary outcome. Batch scoring can carry an identifier through to the output. The [validator](../src/schema.py) ignores extra columns.

## Input fields

Use a comma-separated file with the exact headers below, a decimal point for fractions and empty cells for missing values. The examples describe the [synthetic sample file](../examples/synthetic/predict.csv). They illustrate units and conventions without imposing additional range checks.

| Field | Meaning and unit | Example | Missing allowed |
|---|---|---:|:---:|
| `loan_amount` | Loan principal in monetary units | 15000 | No |
| `credit_score` | Credit score in points | 680 | No |
| `debt_to_income_pct` | Debt-to-income ratio in percentage points. Enter 35 for 35% | 35 | No |
| `years_employed` | Employment duration in years | 4 | Yes |
| `num_prev_loans` | Count of previous loans | 2 | No |
| `loan_duration_months` | Loan term in months | 36 | No |
| `income` | Income in the same currency as the loan. The demo assumes annual income | 60000 | Yes |
| `account_balance` | Account balance in the same currency as the loan | 4500 | Yes |

All eight columns must be present and numeric. The validator rejects infinite values. Counts and durations use whole numbers in the demo. The validator also accepts fractional numeric values.

| Additional field | Type | Usage |
|---|---|---|
| `loan_default` | Binary integer | Required for training. 1 means default and 0 means no default. Both classes must occur. Excluded from the model inputs. |
| `row ID` | Text | Optional identifier copied to prediction output. Use a unique value per row to join predictions back to inputs. |

## From raw values to 19 model features

The [transformer](../src/features.py) rounds credit scores down to groups of 10, debt-to-income percentages up to groups of 5 and employment duration down to whole years. It keeps previous loan counts and term lengths unchanged. It also computes two grouped ratios, `floor(10 × loan_amount / income)` and `floor(2 × loan_amount / account_balance)`. A zero denominator produces a missing ratio.

For each of these seven measurements, the transformer learns two cutoffs on the training partition and produces 14 above-cutoff flags. Three more flags mark missing employment duration and missing ratios. Two counters aggregate the flags into `severe_risk_count` and `total_risk_points`. Training fails if any measurement yields fewer than two cutoffs.

## Prediction output

The [scoring sample](../examples/synthetic/predict.csv) contains the eight inputs and a synthetic identifier. The `predict` command returns that identifier when supplied, a model score (`default_probability`, 0–1) and a binary `Predicted-Loan-Default` label. A score at or above the saved threshold receives label 1. The optional `train --unlabeled` export contains only the identifier and label.

## Synthetic data provenance

The [generator](../scripts/generate_sample_data.py) uses seed 42 by default and reads no private data. It randomly draws fictional values, samples labels from a logistic formula and then masks approximately 7% of each nullable field independently. The first 5,000 rows form the labeled file. The remaining 250 form the scoring file with labels omitted. The labeled synthetic rows are test fixtures only. The serving MLP is refit on all 20,000 original rows. Scoring synthetic examples illustrates inference and does not measure performance on the original holdout.
