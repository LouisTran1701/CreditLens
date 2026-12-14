# CreditLens

**A clearer view of credit risk.**

CreditLens is a React and FastAPI app for exploring how a loan default model responds to changes in a fictional application. Compare two applicants, test a change to one loan, or score a CSV portfolio. **Behind the model** connects the interactive charts to the notebooks and results behind a ten-model benchmark.

[Quick start](#quick-start) · [Model results](#model-results) · [Data dictionary](docs/data_dictionary.md) · [Architecture](docs/architecture.md)

> **Educational demo.** Use fictional inputs only. The scores have not been validated as real-world default probabilities. Do not use them to make lending decisions.

![CreditLens Simulator showing a fictional loan, an 87.70% model score and the 54% classification threshold](docs/images/simulator.png)

## Explore the app

| View | What you can do |
| --- | --- |
| Simulator | Score a preset or enter eight loan fields. Add a second applicant and select a comparison row to see what the difference means. |
| What-if | Edit a copy, review the changed inputs and compare scores in percentage points. The original loan stays fixed. |
| Batch Prediction | Try the [250-loan sample](examples/synthetic/predict.csv) or upload 1–5,000 rows. Filter, sort, inspect a loan and export all results in input order. |
| Behind the model | Explore 12 numerical features and seven fields with missing values. Inspect learned cutoffs, compare classifiers and examine holdout errors. |

**Try one change.** Run Example 01 in Simulator, open **What-if scenario**, change debt-to-income from 39.3% to 25% and run the comparison. With the project MLP, the score falls from 87.70% to 12.14%, a difference of −75.56 percentage points. This illustrates the model's response to one input. It does not establish a causal effect.

## Quick start

### Explore the public repository

Use [uv](https://docs.astral.sh/uv/) with Python 3.14. The summary reads the [saved metrics](results/metrics/) and runs without training or access to private files.

```bash
git clone https://github.com/LouisTran1701/CreditLens.git
cd CreditLens
uv sync --locked
uv run python main.py summary
```

You can also browse the [EDA notebook](notebook/1_eda_preprocessing.ipynb), [feature engineering](notebook/2_feature_engineering.ipynb) and [model comparison](notebook/5_model_comparison.ipynb) directly on GitHub.

**Data availability.** The original loan records and trained model are private. The public clone supports benchmark summaries, frontend builds and tests. Starting the prediction API requires the original labeled CSV or a trusted model bundle trained on it. Synthetic data is used only for sample inputs and tests.

### Run the app locally

Use Node.js 24 and npm for the [frontend](frontend/). If you have the original labeled CSV, place it at `data/loan_dataset.csv` and run the training command below. Skip training if you already have the trusted project bundle at `models/mlp_pipeline.joblib`. Only load Joblib files from a trusted source.

```bash
uv run python main.py train
```

Build the frontend before starting FastAPI so it can serve all five React routes.

```bash
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn api.main:app --no-access-log
```

Open [CreditLens](http://127.0.0.1:8000/) and accept the demo notice. The same server provides [API documentation](http://127.0.0.1:8000/docs) and [model metadata](http://127.0.0.1:8000/api/model/info). For live frontend editing, run `npm run dev --prefix frontend` in a second terminal.

### Score a CSV from the command line

With the trusted bundle in place, the CLI and web app use the same [inference code](src/inference.py).

```bash
uv run python main.py predict --input examples/synthetic/predict.csv --output results/sample_predictions.csv
```

Include all eight [input columns](docs/data_dictionary.md#input-fields). Only `income`, `years_employed` and `account_balance` may be empty. The browser parses CSV files locally and sends the eight model fields to FastAPI. It keeps row IDs in the browser. Git ignores local exports matching `results/*_predictions.csv`.

## Model results

The multilayer perceptron (MLP) achieved **88.30% accuracy** on the 4,000-loan holdout, up from 82.90% with raw features. That is [216 additional correct predictions](results/refit_comparison.csv). LightGBM achieved the highest average precision. Because the holdout informed model selection, an independent dataset is still needed to assess generalization.

<details>
<summary>Compare all ten classifiers on the same holdout</summary>

| Model | Threshold | ROC-AUC | Avg. precision | F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Neural Network (MLP)** | 0.54 | **0.8753** | 0.8146 | **0.8438** | **0.8830** |
| **Decision Tree** | 0.51 | 0.8717 | 0.8124 | 0.8300 | 0.8715 |
| **Logistic Regression** | 0.47 | 0.8711 | 0.8183 | 0.8261 | 0.8682 |
| **AdaBoost** | 0.49 | 0.8697 | 0.8125 | 0.8132 | 0.8600 |
| **Support Vector Machine (SVM)** | 0.43 | 0.8692 | 0.8112 | 0.8271 | 0.8692 |
| **CatBoost** | 0.47 | 0.8689 | 0.8168 | 0.8386 | 0.8788 |
| **XGBoost** | 0.49 | 0.8687 | 0.8169 | 0.8364 | 0.8780 |
| **Random Forest** | 0.44 | 0.8683 | 0.8120 | 0.8390 | 0.8790 |
| **LightGBM** | 0.47 | 0.8679 | **0.8188** | 0.8354 | 0.8765 |
| **K-Nearest Neighbors (KNN)** | 0.43 | 0.8573 | 0.7885 | 0.8256 | 0.8680 |

All models use the same 19 engineered features. The [metric files](results/metrics/) store average precision as `pr_auc`. Accuracy and F1 use each model's threshold selected from out-of-fold predictions.

</details>

### From eight inputs to a prediction

1. **Split.** Reserve a stratified 20% holdout from 20,000 original labeled loans using seed 42. Use the remaining 16,000 for five-fold cross-validation.
2. **Engineer features.** The [transformer](src/features.py) derives seven measurements. Within each training fold, LightGBM decision stumps learn two cutoffs per measurement. Fourteen cutoff flags, three missingness flags and two counters form the 19 model inputs.
3. **Select a threshold.** The [MLP pipeline](src/training.py) fits scaling and classification inside each fold. It maximizes out-of-fold accuracy across thresholds from 0.20 to 0.80, breaking ties toward 0.50. The selected MLP threshold was 0.54.
4. **Evaluate and refit.** Evaluate on the holdout before refitting on all 20,000 loans. The default CLI and API verify the recorded training fingerprint and row count. A score at or above the saved threshold receives class 1.

The [MLP](notebook/3e_neural_network_benchmark.ipynb) and [Random Forest](notebook/3c_random_forest_benchmark.ipynb) notebooks document the two models compared in the Evaluation tab.

## Development

### Run checks

After `uv sync --locked` and `npm ci --prefix frontend`, run these checks from the repository root.

```bash
uv run python -m unittest discover -s tests -v
npm run lint --prefix frontend
npm test --prefix frontend
npm run build --prefix frontend
```

The Python suite skips the original-model integration test when the private bundle is absent. With Chrome installed and the built app running on port 8000, run `npm run e2e --prefix frontend` for desktop and mobile browser tests.

### Reproduce the research

| Command | Output | Data required |
| --- | --- | --- |
| `uv run python scripts/generate_sample_data.py --seed 42` | [5,000 labeled test fixtures and 250 sample inputs](examples/synthetic/) | None |
| `uv run python -m scripts.build_insights` | [EDA and holdout aggregates](results/insights.json) | Original labeled CSV and saved benchmark metrics |
| `uv run python -m scripts.build_feature_evidence` | [Credit score cutoffs and permutation importance](frontend/src/featureEvidence.json) | Original labeled CSV |

Rebuild the frontend after regenerating feature evidence or sample inputs. See [Model Insights aggregates](docs/architecture.md#model-insights-aggregates) for the research settings. To rerun the full notebooks, supply the labeled and unlabeled datasets in `data/`. Individual notebooks may also require Jupyter, XGBoost, CatBoost or SHAP.

### Train a separate CLI model

For experiments with your own compatible labeled CSV, use a separate artifact path. Include both classes in `loan_default`. The web app continues to require the original-data model.

```bash
uv run python main.py train --data data/train.csv --artifact models/run1.joblib --results-dir results/training/run1
uv run python main.py predict --input data/new.csv --artifact models/run1.joblib --output results/run1_predictions.csv
```

Add `--tune` to compare six MLP configurations, `--unlabeled data/new.csv` for a two-column prediction export or `--no-save-outputs` to save only the artifact. Reusing an artifact path replaces the previous model.

## Documentation

[Product requirements](docs/PRD.md) · [Design guide](docs/DESIGN.md) · [Architecture and API](docs/architecture.md) · [Data dictionary](docs/data_dictionary.md) · [Implementation plan (Vietnamese)](docs/plan.md)

## License

The project code and documentation are available under the [MIT License](LICENSE). This license does not grant rights to the original dataset.
