# CreditLens · MVP architecture

The [CLI](../main.py) and FastAPI use the same fitted MLP for the [MVP](PRD.md). React handles session state and local CSV processing. The [design guide](DESIGN.md) defines presentation and interaction.

## System overview

```mermaid
flowchart LR
    CSV[Local CSV] --> UI[Vercel · React + TypeScript]
    UI -->|Custom loans via /api| API[Render · Docker + FastAPI]
    API --> Score[Shared Python scoring function]
    CLI[Prediction CLI] --> Score
    Original[Original labeled CSV · 20000 loans] --> Train[Offline training and final refit]
    Train --> Model[Private mlp_pipeline.joblib]
    Samples[Synthetic sample inputs] --> UI
    Model --> Score
    Research[Saved research metrics] --> Export[Offline snapshot builder]
    Score -->|Fictional examples| Export
    Export --> UI
```

| Layer | Responsibility |
|---|---|
| `frontend/` | React, TypeScript and Vite. Own navigation, form state, CSV parsing, charts and export. |
| `api/` | FastAPI validates requests, loads the original-data MLP and exposes predictions and research summaries. |
| [src/](../src/) | Share validation, feature engineering and scoring between the CLI and API. |
| [results/metrics/](../results/metrics/) | Supply the ten-model research benchmark independently of the serving model. |

## Model lifecycle

[Offline training](../src/training.py) splits labeled data into stratified training and holdout sets. Within each training fold, LightGBM stumps learn cutoffs for seven measurements derived from eight inputs. The [transformer](../src/features.py) produces 19 features. A standard scaler and MLP fit on that fold. Out-of-fold accuracy determines the classification threshold.

Training uses 16,000 original rows for fitting and threshold selection and 4,000 held-out rows for evaluation. After evaluation, the final refit uses all 20,000 original rows. The benchmark reports pre-refit evaluation. The serving threshold comes from the artifact, even if a future build changes the threshold.

The default training target is `models/mlp_pipeline.joblib`. [Training](../src/training.py) checks the file SHA-256 and row count against [the original dataset fingerprint](../src/config.py) before writing to that path. Use a separate path for test artifacts. Preserve the original CSV bytes, including line endings. The pinned digest identifies the dataset and does not authenticate a Joblib file. Load only trusted artifacts.

[Inference](../src/inference.py) exposes `score_loaded` for both callers. Each worker loads its local artifact once, verifies the training fingerprint, feature schema, MLP classes and threshold, and runs a startup probe. The first 12 hex digits of the artifact SHA-256 identify its version. Missing, legacy or mismatched bundles block startup. There is no fallback model. The server does not read the raw training CSV. Class 1 means the full-precision score meets or exceeds the saved threshold.

Synthetic data is limited to example inputs and tests. The browser bundles the 250-row scoring CSV and example presets. The 5,000-row labeled CSV supports temporary test fixtures only. Tests isolate the fixture fingerprint and check that the real serving configuration rejects it.

## API contract

All routes use the `/api` prefix. Publish request and response schemas through FastAPI's OpenAPI documentation.

| Method and route | Contract |
|---|---|
| `GET /health` | Report readiness only after the model loads and passes validation. |
| `GET /model/info` | Return model name, version, threshold, training source and row count. |
| `POST /predict` | Score one loan and return its score, class, missing fields and active indicators. |
| `POST /predict/batch` | Score 1–5,000 loans in one DataFrame. Return results in input order. Allow indicator details for two-row comparisons. |
| `GET /benchmark` | Return holdout metrics from `test_at_opt` and the [feature comparison](../results/refit_comparison.csv), labeled with their research source. |

Both prediction responses include the model version and threshold. Derive indicators from the fitted transformer before scaling. Use the [data dictionary](data_dictionary.md) for field names and units. Require all eight keys, preserve zero and accept JSON null only for the three nullable fields. Validate with Pydantic and the [shared schema](../src/schema.py). Reject invalid requests atomically with HTTP 422 and field-level errors, including row positions for batches.

## Browser state and page flows

Home and Insights open directly. Require acknowledgment on the first visit to any scoring tool. Store only the acknowledgment in sessionStorage with an in-memory fallback. Keep the artifact version in API responses and display the model name in React.

Keep loans and results in memory above the routes. Navigation preserves state and refresh clears it. Disable duplicate submissions and discard responses for edited inputs or superseded requests.

| Page | Data flow |
|---|---|
| Landing Page · `/` | Open Simulator with a preset or load the [250-row sample](../examples/synthetic/predict.csv) into batch preview. Display the precomputed pair and warm the service in the background. |
| Simulator · `/simulator` | Score one applicant or submit two independent loans together. React outlines the lower debt-to-income and model score and the higher value on other rows. Skip ties and missing pairs. Clear highlights on edit. |
| What-if · `/what-if` | Copy a selected loan or preset into a fixed original and editable scenario. Score both in one request for custom scenarios. Compare indicators and compute `100 × (scenario − original)` in percentage points. |
| Batch Prediction · `/batch` | Keep original rows and scores separate from search, filters, sorting and pagination. Pass a copy to Simulator or What-if so returning preserves the table. |
| Model Insights · `/insights` | Keep one route and four local tabs. Load the static research chunk and demo metadata without calling FastAPI. Preserve benchmark sorting across tab switches. |

### Model Insights aggregates

`GET /api/benchmark` keeps `source`, `models` and `comparison` compatible with the [original schema](../api/schemas.py). [Validation](../api/diagnostics.py) checks each optional section independently. The browser never needs the private dataset.

| Tab | Source and contract |
|---|---|
| Data Exploration | `exploration` contains training class counts, ordered bins for 12 numerical features, and missing/observed groups for seven fields. Groups include sample sizes, default counts and Wilson intervals. Record missing denominators separately from observed bins. |
| Feature Engineering | Join the five original/engineered accuracy pairs in `comparison` by model name. Derive percentage-point differences before rounding. Use the [transformer](../src/features.py) for feature definitions and the bundled feature evidence for the credit-score demo. |
| Benchmark | Sort the ten `models` from `test_at_opt` locally. Share the selected metric and sort order between the ranking chart and table. Use the saved average precision for PR-AUC. |
| Evaluation | `evaluation` contains the research threshold, MLP confusion counts, precision, recall, grouped error counts and aggregate ROC/PR coordinates for MLP and Random Forest. Label the point bands 0–5, 6–7 and 8–14. Read permutation importance from the bundled feature evidence. |

Run `uv run python -m scripts.build_insights` with the original CSV in `data/` to rebuild [the versioned aggregates](../results/insights.json). The [builder](../scripts/build_insights.py) follows report §§2–5. It records seed 42, split, cohort sizes, model identifiers and thresholds. Training deciles include their upper bound and the first includes the minimum. Wilson intervals use z = 1.96. Curve coordinates are simplified for display after computing metrics from full precision predictions.

Run `uv run python -m scripts.build_feature_evidence` to regenerate [feature evidence](../frontend/src/featureEvidence.json) from the original labeled CSV. The [builder](../scripts/build_feature_evidence.py) fits the research pipeline on 16,000 training rows and records the two credit-score cutoffs. It permutes engineered features on the 4,000-row holdout with 20 repeats per feature, using the classifier’s default prediction rule. It records the top ten mean accuracy drops in percentage points and their standard deviations. Vite bundles the JSON at build time.

**Reproducibility note.** Section 4 lists 500 Random Forest trees. The [benchmark notebook](../notebook/3c_random_forest_benchmark.ipynb) uses 350. Only the 350-tree configuration reproduced the saved ROC-AUC (0.8682638912) and average precision (0.8119958606). The builder checks all seven saved metrics for both classifiers within 1e-10 before writing the file.

Reproduce the original stratified split, fit preprocessing on training rows only and derive diagnostics from held-out predictions **before** the full refit. Validate against saved metrics. Never use the serving artifact, uploaded loans or unlabeled prediction CSVs for holdout diagnostics.

Expose only approved aggregates. Exclude raw records, IDs, individual scores and curve thresholds. Keep the local report and its images out of runtime dependencies. If an optional section is missing or fails verification, omit it and render an unavailable state for that panel. Keep the existing benchmark and scoring flows available.

**CSV handling.** Parse locally, check headers and row limits, preview ten rows and report invalid cells before submission. Ignore extra columns with a notice. Keep text IDs in the browser, generate missing IDs from row numbers and join responses by input position. Send only the eight model fields. Compute summaries over the full batch and export all rows in original order with ID, inputs, full-precision score and class.

## Deployment and verification

[Manual releases](deployment.md) deploy FastAPI to Render and Vite to Vercel. The Vercel proxy and local Vite proxy keep requests same-origin. Local FastAPI can still serve a prebuilt frontend. The single worker limits both prediction routes to a combined 60 submissions per rolling minute and returns 429 with Retry-After on excess. No per-client identifiers are retained.

The [snapshot exporter](../scripts/build_demo.py) reuses the API validation and prediction functions. Only bundled fictional loans carry saved results. Check all eight inputs against the original before reuse. Send both sides of custom comparisons together, and always send user-uploaded batches live. Build verification rejects a changed sample CSV until its predictions are regenerated.

Home and acknowledged tools share a readiness check with a 90-second deadline and a five-minute success cache. Stop probing on Insights. A valid submission waits for readiness and checks cancellation before POST. No background keep-alive runs. Predictions time out after 45 seconds and require explicit retry.

Before release, verify CLI and API score parity, threshold equality, nullable inputs and failed model loading. Test paired comparisons, stale responses, CSV validation, export order and the 5,000-row limit. Measure latency and memory at that limit before accepting synchronous scoring. Run both sample journeys on desktop and mobile, including keyboard navigation and retry after failure.
