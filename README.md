# CreditLens

**Exploring loan default risk through data analysis and machine learning**

**[Live demo](https://creditlens-demo.vercel.app/)** · [Behind the model](https://creditlens-demo.vercel.app/insights)

How much can we improve loan default prediction by changing how we represent borrower risk? Across five model families, the largest gain came from a small neural network. Its holdout accuracy rose from **82.90% to 88.30%**. My submission scored **87.93% on Kaggle’s public test set**. I built CreditLens after the study to let readers explore the findings and test how the model responds to fictional loans.

**20,000 labeled loans · 10 classifiers · 19 engineered features**

[Key findings](#key-findings) · [Research](#01-problem-formulation) · [Interactive demo](#09-from-research-to-interactive-demo) · [Notebooks](#notebooks) · [Reproducibility](#11-reproducibility)

![CreditLens compares the same fictional loan at two debt-to-income ratios. The original score is 87.70% and the scenario score is 12.14%.](docs/images/what-if.png)

*One fictional application, one change. The [what-if case study](#what-if-case-study) traces this comparison back to a pattern in the training data.*

### Key findings

| Question | Finding |
| --- | --- |
| Did the engineered representation help? | Holdout accuracy increased by 1.95–5.40 percentage points across five paired runs. |
| Which model led the benchmark? | A multilayer perceptron (MLP) with two hidden neurons reached 88.30% holdout accuracy. |
| How did the submission perform on Kaggle? | It scored **87.93%** on the public test set. |
| How close was the runner-up? | Random Forest classified 16 fewer loans correctly, a gap of 0.40 percentage points. |
| Where did the MLP miss defaults? | The lowest risk-point band accounted for 78.4% of false negatives. |

> The public repository includes notebooks, aggregate results and screenshots. Home, Model Insights and the built-in examples work without a backend. Custom predictions require the private model on the server. Use fictional inputs only. Scores are uncalibrated for real-world use and should never guide lending decisions.

## 01. Problem formulation

Each row represents one loan. The binary target `loan_default` equals 1 for default and 0 otherwise. A false negative misses a default and could expose a lender to losses. A false positive flags a loan that would have been repaid and could mean a missed lending opportunity.

| Research question | Investigation |
| --- | --- |
| Which borrower characteristics are associated with default? | Compare default rates across training groups. |
| Can relationships between financial variables improve predictions? | Screen ratios and compare feature sets. |
| Once risk indicators are available, how much does model complexity matter? | Benchmark ten classifiers on the same representation. |
| Where does the selected model fail? | Inspect errors by risk points and decision threshold. |

Without a measured cost for either error, I used **accuracy** to compare classification decisions, giving each mistake equal weight. Recall measures how many defaults the model catches. Precision measures how often a flag is correct. F1 combines the two. ROC-AUC and average precision (AP) evaluate ranking across thresholds.

## 02. Dataset and data quality

The [data audit](notebook/1_eda_preprocessing.ipynb) identified 19 candidate inputs alongside the target. Twelve are numerical, six are categorical and one records the application date. A separate file contains 15,000 unlabeled applications with matching inputs. Only the 20,000 labeled loans contributed to evaluation.

A stratified split with seed 42 assigned 16,000 loans to training and 4,000 to the holdout. I used the training portion to explore relationships and screen variables.

![Of 16,000 training loans, 6,186 defaulted. Education level had the most missing values at 16.4%.](docs/images/dataset-overview.png)

*The ring shows the training default rate. Bars show the percentage of training records missing each field.*

The final model starts with [eight raw inputs](docs/data_dictionary.md#input-fields) across five groups. The transformer converts them into 19 features. The coincidence in column counts hides a substantial change in what the classifier sees.

| Group | Inputs | What they describe |
| --- | --- | --- |
| Credit history | Credit score, previous loan count | Prior borrowing |
| Financial capacity | Income, account balance | Financial resources |
| Loan terms | Loan amount, duration | Size and length of exposure |
| Financial burden | Debt-to-income ratio (DTI) | Existing debt relative to income |
| Employment | Years employed | Employment history |

## 03. Exploratory data analysis

![Default rates drop sharply between the second and third credit score deciles and climb after the seventh DTI decile.](docs/images/default-rates.png)

*Each point represents a training decile. Whiskers show 95% Wilson intervals. The dashed line marks the 38.66% training average. [Source counts](results/insights.json)*

### How does credit history relate to default?

The default rate fell from 73.8% in the second credit score decile to 46.6% in the third. Across the upper five deciles, it stayed between 21% and 25%. The change around the lower end suggested that a few score ranges could capture much of the variation.

### Does the relationship with debt burden change?

For the first seven DTI deciles, default rates ranged from 28.9% to 32.0%. In the last three, they rose to 47.6%, 59.9% and 67.5%. That pattern suggested testing a threshold effect. The deciles describe observed groups. The training algorithm selects its own cutoffs.

### Is missingness informative?

The direction depended on the field. Loans with missing balances defaulted more frequently, while loans with missing employment duration defaulted less frequently. Income showed little separation.

| Field | Default rate if missing | If observed | Difference |
| --- | ---: | ---: | ---: |
| Account balance | 47.9% | 38.0% | +9.9 pp |
| Years employed | 30.7% | 39.4% | −8.6 pp |
| Income | 38.4% | 38.7% | −0.3 pp |

*Differences use unrounded rates. Throughout this study, pp means percentage points.*

### Do expenses add information beyond income?

Monthly expenses and income were strongly correlated (r = 0.90). To look for additional information, I grouped borrowers by income quartile, then compared expense levels within each group. In the second quartile, default rates ranged from 37.9% to 39.5% with overlapping confidence intervals. The analysis found no consistent ordering by expenses.

| Observation | Hypothesis | Modeling decision |
| --- | --- | --- |
| Credit score plateaus | Ranges may capture the strongest differences | Learn score cutoffs |
| Default rises at higher DTI | Debt burden may have threshold effects | Test DTI flags |
| Missingness varies by outcome | Unavailable values may carry information | Preserve missingness flags |
| Expenses track income | Some financial inputs may be redundant | Evaluate a smaller input set |

## 04. Feature engineering and experiments

### Financial ratios

A loan of 20,000 represents a different commitment for someone earning 25,000 than for someone earning 100,000. I screened eight candidate financial features on training data. Four illustrate how the choice of denominator matters.

| Candidate | Individual ROC-AUC |
| --- | ---: |
| Balance minus loan amount | 0.6157 |
| Loan-to-balance | 0.6111 |
| Loan-to-income | 0.5954 |
| Expense-to-income | 0.5065 |

Expense-to-income ranked loans little better than chance. The balance difference led this screen, but a single-variable ranking cannot tell us how much information two related features share. I retained loan-to-balance and loan-to-income to express exposure relative to both available funds and earnings.

### Feature interactions and missing data

The [feature experiments](notebook/2_feature_engineering.ipynb) used TreeSHAP to examine interactions in tree models. Introducing the two ratios reduced the prominence of interactions between loan amount and its two denominators. In the raw model, the strongest numerical pair was credit score and DTI. Its interaction magnitude was roughly seven times that of the strongest numerical–categorical pair.

I also compared ways to handle missing values in continuous features, keeping missingness flags throughout.

| Model family | Five-fold validation finding |
| --- | --- |
| LightGBM, XGBoost, Random Forest, Decision Tree | Native missing-value handling gave the lowest log loss for each. LightGBM's ROC-AUC was slightly higher with median imputation (0.85569 vs. 0.85544). |
| MLP and logistic regression | Median imputation edged out a hybrid approach that iteratively imputed income and expenses, measured by ROC-AUC. |

These tests informed the exploratory baselines. The final classifier receives binary flags and counters, so it never needs to infer a continuous value for a missing ratio.

### Learning risk indicators

![Eight inputs yield seven measurements, which produce 14 threshold flags, three missingness flags and two counters.](docs/images/features.svg)

*The [transformer](src/features.py) learns the split points from training labels and keeps them fixed when scoring new rows.*

The seven measurements cover credit score, DTI, employment duration, previous loans, loan term and the two ratios. I grouped credit scores by tens and rounded DTI up to five-point intervals. A zero denominator makes a ratio unavailable.

For each measurement, LightGBM decision stumps propose splits. The transformer sums the gain at each split and retains the two highest-gain cutoffs. On the 16,000-row fit, credit score cutoffs of 57.5 and 64.5 on the grouped scale translated to these flags for integer scores.

| Credit score | Score ≥ 580 | Score ≥ 650 |
| ---: | :---: | :---: |
| 520 | 0 | 0 |
| 620 | 1 | 0 |
| 710 | 1 | 1 |

Three flags mark missing employment duration and unavailable ratios. Two counters summarize how many measurements fall in severe ranges and how many risk points accumulate across all seven. For example, a low credit score adds two points and a middle score adds one.

### Did the representation help?

The feature notebook first screened alternatives before tuning. The [paired comparison](results/refit_comparison.csv) below covers five model families with saved raw and engineered runs. The subsequent ten-model benchmark uses only the engineered representation.

![Holdout accuracy increased for all five classifiers, led by a 5.40 percentage-point improvement for the MLP.](docs/images/feature-impact.png)

*Each line connects two runs of one model family on the same 4,000 holdout loans.*

| Model | Raw OOF accuracy | Engineered OOF accuracy | Extra correct on holdout |
| --- | ---: | ---: | ---: |
| MLP | 82.11% | 87.64% | 216 |
| Random Forest | 84.54% | 87.23% | 102 |
| CatBoost | 84.23% | 87.06% | 138 |
| LightGBM | 84.81% | 87.05% | 81 |
| XGBoost | 84.89% | 86.96% | 78 |

Out-of-fold (OOF) accuracy improved in all five comparisons too. The MLP went from the weakest raw baseline to the strongest engineered result. These comparisons measure complete pipelines, leaving the contribution of each feature group unresolved.

## 05. Modeling methodology

```text
20,000 labeled loans
  ├─ 16,000 training → five-fold validation → configuration and threshold
  └─  4,000 holdout  → evaluate fitted candidates → compare models
                                                    ↓
                                     refit selected MLP on all 20,000
```

1. **Control leakage.** Within each fold, fit the supervised transformer on training rows only. The MLP also learns scaling parameters there. Each validation loan receives a score from a model that did not train on it.
2. **Tune on OOF predictions.** The [MLP search](src/training.py) compares six configurations by optimized OOF accuracy, breaking ties with lower log loss. For each configuration, search thresholds from 0.20 to 0.80 and favor the value closest to 0.50 on ties.
3. **Evaluate and refit.** Fit each selected configuration on 16,000 loans before evaluating the holdout. The application uses a later refit on all labeled records. All reported holdout results precede that refit.

## 06. Results and model selection

### Benchmark results

All ten classifiers used the same 19 features. Accuracy and F1 use each model's OOF-selected threshold. The [metric files](results/metrics/) store average precision as `pr_auc`.

| Classifier | Accuracy | F1 | ROC-AUC | AP |
| --- | ---: | ---: | ---: | ---: |
| **MLP** | **88.30%** | **0.8438** | **0.8753** | 0.8146 |
| Random Forest | 87.90% | 0.8390 | 0.8683 | 0.8120 |
| CatBoost | 87.88% | 0.8386 | 0.8689 | 0.8168 |
| XGBoost | 87.80% | 0.8364 | 0.8687 | 0.8169 |
| LightGBM | 87.65% | 0.8354 | 0.8679 | **0.8188** |
| Decision Tree | 87.15% | 0.8300 | 0.8717 | 0.8124 |
| Support Vector Machine | 86.93% | 0.8271 | 0.8692 | 0.8112 |
| Logistic Regression | 86.83% | 0.8261 | 0.8711 | 0.8183 |
| K-Nearest Neighbors | 86.80% | 0.8256 | 0.8573 | 0.7885 |
| AdaBoost | 86.00% | 0.8132 | 0.8697 | 0.8125 |

### Ranking performance

![ROC and precision–recall curves for the MLP and Random Forest on the holdout.](docs/images/ranking-curves.png)

*Dotted lines show random ranking in ROC space and default prevalence in precision–recall space. The curves use simplified display coordinates. Metrics use full-precision predictions.*

The curves largely overlap. Both models lose precision as recall approaches 100%, meaning that catching the last few defaults requires flagging many more loans.

### Why select the MLP?

The [MLP](notebook/3e_neural_network_benchmark.ipynb) led on accuracy, F1 and ROC-AUC with a single hidden layer of two neurons. Its accuracy exceeded [Random Forest](notebook/3c_random_forest_benchmark.ipynb) by 0.40 pp. LightGBM led on AP, and logistic regression reached a ROC-AUC just 0.0042 below the MLP.

On this split, changing the MLP's input representation produced a much larger observed difference than switching between the two leading classifiers. A simple classifier remained competitive once the transformer had captured nonlinear relationships. These small gaps do not establish statistical superiority.

## 07. Model interpretability

![Permutation ranking of ten engineered features. The credit score flag at 650 and total risk points lead the ranking.](docs/images/permutation-importance.png)

*Each bar shows the mean holdout accuracy loss after shuffling one feature. Whiskers show one standard deviation over 20 repeats. The [analysis](scripts/build_feature_evidence.py) used the classifier's default decision rule.*

Shuffling the credit score flag at 650 reduced accuracy by 9.21 pp on average. Shuffling total risk points reduced it by 8.26 pp. The prominence of credit score and DTI matches the patterns observed during exploration.

The counters depend on the same measurements as the flags. Shuffling one flag can therefore produce combinations that would never occur together. The [importance values](frontend/src/featureEvidence.json) describe model reliance. They cannot be added together or interpreted as causal effects.

## 08. Error analysis and practical implications

### What does 88.30% accuracy hide?

At 0.54, the MLP caught 1,264 of 1,547 defaults (81.71% recall). Of 1,449 flagged loans, 87.23% actually defaulted.

![Confusion matrix with 2,268 true negatives, 185 false positives, 283 false negatives and 1,264 true positives. The lowest band accounts for 222 missed defaults.](docs/images/holdout-errors.png)

*The left panel counts loans. The right splits errors by the engineered risk-point total, which is separate from the model score.*

### Where did errors concentrate?

**222 of 283 missed defaults (78.4%)** came from the 0–5 point band, which contained 2,110 of 4,000 loans. That makes this group a useful starting point for investigating overlooked patterns. Its share of all misses differs from its within-group false negative rate, which requires the actual default count in that band.

### Did threshold optimization matter?

Moving from 0.50 to 0.54 removed one false positive and recovered no additional defaults. [Accuracy](results/metrics/neural_network.json) rose from 88.275% to 88.300%, a gain of only 0.025 pp. Assessing whether another threshold would justify more false alarms requires a cost estimate for each error.

## 09. From research to interactive demo

After comparing the models, I built CreditLens to make the evidence easier to explore. **Behind the model** follows the research sequence through Data Exploration, Feature Engineering, Benchmark and Evaluation.

![Behind the model shows the ten classifiers ranked by holdout accuracy.](docs/images/behind-the-model.png)

*The Benchmark tab lets readers change the ranking metric and see how the ordering changes.*

### What-if case study

In [Simulator](docs/images/simulator.png), run Example 01 and open **What-if scenario**. Change only DTI and run the comparison shown at the top of this page.

| | Original | Scenario |
| --- | ---: | ---: |
| DTI | 39.3% | 25.0% |
| Model score | 87.70% | 12.14% |
| Predicted class | Default | Non-default |

The change crosses a learned DTI cutoff and removes an active indicator. The score falls by **75.56 pp**. This illustrates the fitted model's sensitivity for one fictional profile. It cannot tell us what would happen to a real borrower who reduced their debt.

**Batch Prediction** lets readers explore a [250-loan synthetic portfolio](examples/synthetic/predict.csv) and open individual rows in the simulator.

### System architecture

![Research produces bundled feature evidence, saved evaluation metrics and a private refitted pipeline for the demo.](docs/images/research-workflow.svg)

*Research summaries and fictional examples are bundled with React. Custom predictions run in a separate FastAPI container.*

The Vercel frontend shows the research, three presets, a What-if example and a 250-loan portfolio from [versioned snapshots](frontend/src/generated/). Home starts the prediction service in the background. Opening Model Insights directly makes no API calls. Changing inputs or uploading a custom CSV uses the live model through the Vercel proxy. The first live request can take about a minute while [Render Free starts](https://render.com/docs/free).

For predictions, FastAPI loads the private bundle once per worker. The API and command line share the same fitted transformer, scaler, classifier and threshold. The browser parses uploaded CSV files locally, keeps identifiers in memory and sends only the eight model fields. It matches scores to rows in their original order. The server can score new applications without reading the training CSV. [Architecture and API details](docs/architecture.md)

[Manual deployment guide](docs/deployment.md) · [API smoke check](scripts/check_demo.py)

## 10. Limitations and future research

**Current limitations.** The holdout informed feature development and model selection. A random split cannot establish performance on later cohorts or other populations. Calibration remains unverified, actual error costs are unknown and correlated indicators complicate interpretation.

**Future research.** A new cohort would allow independent validation and uncertainty estimates for paired model differences. Controlled ablations could separate the effects of cutoffs, missingness flags and counters. Calibration checks and cost-sensitive threshold selection would address different questions about score reliability and decision quality.

## 11. Reproducibility

### Notebooks

[01 · Data audit and EDA](notebook/1_eda_preprocessing.ipynb) → [02 · Feature experiments](notebook/2_feature_engineering.ipynb) → [03–04 · Classifier notebooks](notebook/) → [05 · Model comparison](notebook/5_model_comparison.ipynb)

### Explore the public results

Use [uv](https://docs.astral.sh/uv/) with Python 3.14. The summary reads the [saved metrics](results/metrics/) and runs without training or access to private files.

```bash
git clone https://github.com/LouisTran1701/CreditLens.git
cd CreditLens
uv sync --locked
uv run python main.py summary
uv run python -m scripts.build_readme_figures
```

The [figure script](scripts/build_readme_figures.py) rebuilds six PNG charts from public aggregates. Screenshots and SVG diagrams are separate assets. The public clone also supports the frontend build and tests. The synthetic examples do not reproduce the research metrics.

<details>
<summary>Rebuild the research outputs</summary>

| Command | Output | Data required |
| --- | --- | --- |
| `uv run python scripts/generate_sample_data.py --seed 42` | [5,000 labeled test fixtures and 250 sample inputs](examples/synthetic/) | None |
| `uv run python -m scripts.build_insights` | [EDA and holdout aggregates](results/insights.json) | Original labeled CSV and saved benchmark metrics |
| `uv run python -m scripts.build_feature_evidence` | [Credit score cutoffs and permutation importance](frontend/src/featureEvidence.json) | Original labeled CSV |
| `uv run python -m scripts.build_demo` | [Demo examples, portfolio predictions and research](frontend/src/generated/) | Trusted MLP, public aggregates and synthetic inputs |

Regenerate the snapshots whenever the model, sample inputs or research change. Rebuild the frontend afterwards. See [Model Insights aggregates](docs/architecture.md#model-insights-aggregates) for the research settings. To rerun the full notebooks, supply the labeled and unlabeled datasets in `data/`. Individual notebooks may also require Jupyter, XGBoost, CatBoost or SHAP.

</details>

### Explore the demo without a model

With Node 24, run `npm ci --prefix frontend` and `npm run dev --prefix frontend`. Open the Vite URL to browse all four research tabs, try the preset loans and export the sample portfolio. Start FastAPI for live predictions.

<details>
<summary>Run the app and score a CSV locally</summary>

Place the original labeled CSV at `data/loan_dataset.csv` before training. Alternatively, skip training if a trusted bundle is already available at `models/mlp_pipeline.joblib`. Only load Joblib files from a trusted source.

### Run the app locally

Use Node.js 24 and npm for the [frontend](frontend/).

```bash
uv run python main.py train
```

Build the frontend before starting FastAPI so it can serve all five React routes.

```bash
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn api.main:app --no-access-log
```

Open [CreditLens](http://127.0.0.1:8000/) and acknowledge the demo notice when entering a scoring tool. The same server provides [API documentation](http://127.0.0.1:8000/docs) and [model metadata](http://127.0.0.1:8000/api/model/info). For live frontend editing, run `npm run dev --prefix frontend` in a second terminal.

### Score a CSV from the command line

With the trusted bundle in place, the CLI and web app use the same [inference code](src/inference.py).

```bash
uv run python main.py predict --input examples/synthetic/predict.csv --output results/sample_predictions.csv
```

Include all eight [input columns](docs/data_dictionary.md#input-fields). Only `income`, `years_employed` and `account_balance` may be empty. The browser parses CSV files locally and sends the eight model fields to FastAPI. It keeps row IDs in the browser. Git ignores local exports matching `results/*_predictions.csv`.

### Train a separate CLI model

For experiments with your own compatible labeled CSV, use a separate artifact path. Include both classes in `loan_default`. The web app continues to require the original-data model.

```bash
uv run python main.py train --data data/train.csv --artifact models/run1.joblib --results-dir results/training/run1
uv run python main.py predict --input data/new.csv --artifact models/run1.joblib --output results/run1_predictions.csv
```

Add `--tune` to compare six MLP configurations, `--unlabeled data/new.csv` for a two-column prediction export or `--no-save-outputs` to save only the artifact. Reusing an artifact path replaces the previous model.

</details>

<details>
<summary>Run checks</summary>

After `uv sync --locked` and `npm ci --prefix frontend`, run these checks from the repository root.

```bash
uv run python -m unittest discover -s tests -v
npm run lint --prefix frontend
npm test --prefix frontend
npm run build --prefix frontend
```

The Python suite skips the original-model integration test when the private bundle is absent. With Chrome installed and the built app running on port 8000, run `npm run e2e --prefix frontend` for desktop and mobile browser tests.

</details>

## Documentation

[Product requirements](docs/PRD.md) · [Design guide](docs/DESIGN.md) · [Architecture and API](docs/architecture.md) · [Data dictionary](docs/data_dictionary.md) · [Implementation plan (Vietnamese)](docs/plan.md)

## License

The project code and documentation are available under the [MIT License](LICENSE). This license does not grant rights to the original dataset.
