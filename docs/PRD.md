# CreditLens · MVP product requirements

CreditLens lets analysts explore loan risk estimates using fictional inputs. An analyst can screen a CSV, inspect one prediction and test a change. A technical reviewer can trace the result back to the feature pipeline and evaluate the research behind the model.

## Model and data requirements

- Every scoring view uses the same MLP refit on the 20,000 original labeled loans. The CLI default and FastAPI load `models/mlp_pipeline.joblib`. A missing artifact or a mismatch with the original CSV fingerprint blocks startup. Never switch to a synthetic model.
- Synthetic records are exclusively sample inputs and test fixtures. The 250-row CSV, JSON example and presets can be scored by the original-data MLP. The 5,000-row labeled fixture is for isolated tests only. Uploaded inputs never update model weights, thresholds or benchmarks.
- Keep the original records and trained weights private. Return only model metadata, aggregate benchmark results and predictions for submitted inputs. Use “Synthetic inputs only” to describe what the user should submit.
- Verify the original training source and 20,000-row count through `/api/model/info`. The score, label, threshold and version for the same example must agree across single and paired predictions, batch and CLI within numerical tolerance.

## Scope and user journeys

- **Start on the Landing Page.** Choose a single-loan demo, explore a sample portfolio or review the model research without signing in.
- **Explore one loan.** Open Simulator with a sample, run a prediction, inspect the indicators and compare a revised loan with the original.
- **Explore a portfolio.** Open Batch Prediction, try the [250-loan sample](../examples/synthetic/predict.csv) or upload a CSV, review the results and export them. Open any row in Simulator or What-if and return to the same results.
- **Review the evidence.** Open Model Insights to explore training data, inspect feature gains, compare classifiers and review holdout errors.

The MVP excludes accounts, persistent history, lending decisions, policy simulation, SHAP attribution and model retraining in the browser. Portfolio charts live inside Batch Prediction.

## Product requirements

### 1. Landing Page

First-time visitors can understand what CreditLens does and try it without preparing data.

- Serve the page at `/`. Introduce loan risk scoring with a short headline and a preview of a fictional loan and its estimated score. Label the preview as illustrative and bundle both example scores from the trusted MLP.
- Under “A clearer view of credit risk.”, make **Behind the model** the first action and link it to Model Insights. **Try Simulator** opens a fictional preset. Offer **Explore sample portfolio** to open Batch Prediction with the 250-row sample ready for review.
- Show how a user can inspect a loan, change one input in What-if and compare the two scores. Link to What-if, Model Insights and the GitHub repository.
- Keep the fictional-data notice next to the demo actions. Explain that the demo is for exploration only and cannot approve or reject loans.

**Acceptance check.** On desktop and mobile, each demo action reaches its preloaded destination in one click or tap. Both paths work without an account or file upload.

### 2. Simulator

An analyst can score a single loan without preparing a file.

- Offer three fictional presets with different scores. Start with one loaded. Allow numeric edits, validate on edit and reset to the selected preset.
- Follow the [data dictionary](data_dictionary.md) for all eight inputs. Show units and distinguish an unknown value from zero. Employment duration, annual income and account balance may be blank.
- **Run prediction** shows the score, predicted class and active model threshold. The API also returns the artifact version. Show missing inputs and active indicators with plain-language descriptions. Indicators describe model inputs and do not measure causal effects or feature contributions.
- Editing a scored loan invalidates the result. Enable **What-if scenario** only for a current result.
- Add or remove a second applicant with plus and minus controls. Use a numeric table with explanations on hover, focus or tap. Mark required inputs with red asterisks.

**Acceptance check.** A sample scored through the app matches the CLI label and score within numerical tolerance using the same model. A missing required value blocks submission and identifies the field.

Require acknowledgment once per session before entering a scoring tool. Home and Model Insights open directly. Explain that this project demo cannot estimate real-world default probabilities. Use green, yellow and red for low, near-threshold and high scores. The yellow band includes scores within five percentage points of the threshold.

### 3. What-if

An analyst can isolate the effect of changing one or more inputs.

- Accept a loan from Simulator, a batch row or a preset. Keep the original fixed and initialize an editable copy.
- Show changed inputs, both scores and classes, changes in indicators and the signed score difference in percentage points. Compute the difference as scenario minus original using unrounded scores. Show the difference to two decimals or “Almost no change” for magnitudes between zero and 0.005 pp, exclusive. Preserve input precision. If an “Almost no change” result changes the predicted class, explicitly flag the threshold crossing.
- Explain that grouped inputs can yield identical indicators. Reset restores the original values without changing the source loan.

**Acceptance check.** Identical inputs yield zero difference. Editing a scenario leaves the original intact. Reset removes every highlighted change.

### 4. Batch Prediction

An analyst can validate, score and export a portfolio in one session.

1. **Import.** Open file selection when the upload card is clicked. Support drag and drop, a downloadable template and a separate sample button. Accept one CSV with 1–5,000 data rows. Preview the first ten rows and report total, valid and invalid rows plus missing values by field.
2. **Validate.** Require all eight headers. Report missing headers and invalid cells by row and column. Ignore extra columns with a notice. Block the entire batch until errors are corrected. Preserve text identifiers in `row ID` and generate a row number when absent.
3. **Summarize.** Show loan count, mean score, predicted default count and total principal for the full batch. Include a score histogram and predicted class breakdown. Assume one currency per file.
4. **Explore.** Search by ID, filter by class, sort by score and paginate. Preserve filters and page when returning from a loan.
5. **Export.** Download all rows in input order with ID, eight inputs, full-precision score and predicted class, regardless of table filters.

**Acceptance check.** The sample produces 250 results. Filtering and sorting leave the export order and totals unchanged. The same loan yields the same score and class across all three scoring views.

### 5. Model Insights

A reviewer can follow the evidence from data exploration to model errors within one page. Keep five top-level pages. Open Data Exploration by default and link to the relevant [notebooks](../notebook/) from each tab.

| Tab | Reviewer question and required evidence |
|---|---|
| Data Exploration | **Where does default prevalence change?** Show the training target distribution and two independent charts with 12 selectable numerical features, defaulting to Credit Score and DTI. Show missing versus observed rates for all seven fields with missing data. Highlight account balance and employment duration and provide an expandable counts table. Include group sizes and the training baseline. Explain why a single missing-field count can hide opposing associations. |
| Feature Engineering | **Did engineered features help?** Trace eight inputs through seven measurements to 19 features. Explain missingness flags and cutoffs learned inside each fold. Let reviewers change a credit score to see its bin, flags and risk points at the research boundaries of 580 and 650. Compare original and engineered holdout accuracy for the [five paired models](../results/refit_comparison.csv). Highlight the MLP gain from 82.90% to 88.30% (+5.40 percentage points, 216 additional correct predictions). |
| Benchmark | **Why the MLP?** Sort all [ten classifiers](../results/metrics/) by accuracy, F1, ROC-AUC or PR-AUC. Synchronize the ranking chart and table with the selected metric. Explain stratified five-fold validation and threshold selection by out-of-fold accuracy. Discuss the trade-off between the MLP's leading accuracy and LightGBM's higher average precision. |
| Evaluation | **Which errors remain?** At the research MLP threshold of 0.54, show the confusion matrix, precision, recall and errors by total risk points. Compare MLP and Random Forest ROC and precision-recall curves. Explain missed defaults and false alarms with examples from the bands. Show the ten leading engineered features by permutation importance on the pre-refit holdout. |

Label exploration as training data (16,000 loans) and evaluation as the pre-refit holdout (4,000). Show the demo snapshot model name and threshold separately for the MLP refitted on 20,000 loans. Calibration, fairness and external validity remain unverified. Uploaded loans never change research results.

**Acceptance check.** All four tabs work by keyboard and on mobile. Sorting preserves model identities. The confusion matrix totals 4,000 loans and the bands account for all 185 false positives and 283 false negatives. A missing chart has an explicit unavailable state.

## Public demo

Home and acknowledged scoring tools warm the service in the background. Insights loads only bundled data. Serve unchanged examples, the 25% DTI scenario and the sample portfolio from versioned predictions. Label the result source. Score both sides of a custom comparison together. Always send uploaded portfolios through the live API after explicit submission. A delayed or unavailable service must leave samples usable.

## Shared release criteria

- Use the loaded model's threshold. A score equal to or above it receives class 1. Describe scores as model estimates for exploration only. Never present approval or rejection advice.
- Ask users to supply fictional data only. Keep records in memory, exclude loan contents from logs and clear client data on refresh. Do not retain uploaded files or predictions on the server after processing.
- Support keyboard use and mobile layouts following the [design guide](DESIGN.md). Show progress during requests, prevent duplicate submissions and preserve inputs for retry after failure.
- Before release, complete both scoring journeys on desktop and mobile, verify a 5,000-row batch and confirm that empty and oversized files fail with actionable messages.
