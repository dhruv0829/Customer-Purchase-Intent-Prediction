# Project completion report

**Reference:** `Purchase_Intent_XAI_PRD inf.docx`, version 1.0  
**Project:** E-Commerce Purchase-Intent Prediction  
**Status:** The backend/frontend application, EDA, six-model untuned and tuned comparisons, model card, and MLflow registration are implemented and exercised. Docker Compose and hosted CI have not been run end-to-end.

## Project overview

The system estimates whether an e-commerce session converts. It has a separate FastAPI backend and one Streamlit frontend with two distinct scoring interfaces. Real-time scoring excludes `PageValues`; full-session scoring requires it. Each interface uses its matching saved model. New training runs write separately versioned artifacts and do not replace the supplied app models automatically.

## PRD coverage

- **Data and preprocessing:** typed settings, schema/missing/duplicate checks, deterministic behavioral features, and a reusable `ColumnTransformer` pipeline fitted within stratified folds.
- **EDA:** `notebooks/01_eda.ipynb` covers class balance, buyer/non-buyer differences, month and special-day patterns, visitor cohorts, correlation, interactive charts, and chart takeaways. The executed notebook with captured outputs is `notebooks/01_eda_executed.ipynb`.
- **Feature analysis and XAI notebooks:** `notebooks/02_feature_selection.ipynb` compares model-based and permutation importance; `notebooks/03_modeling.ipynb` runs the six-family/two-variant evaluation; `notebooks/04_xai.ipynb` demonstrates global and local SHAP plus LIME. Executed outputs are saved alongside each as `*_executed.ipynb`.
- **Modeling:** Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, and CatBoost, each with and without PageValues. The default run uses five-fold stratified CV and development OOF F1 thresholding. The tuned run uses randomized search on a training-only split and a separate development split for threshold selection.
- **Evaluation:** holdout accuracy, precision, recall, F1, PR-AUC, ROC-AUC, and confusion counts; timestamped predictions; model-based and input-permutation feature importance.
- **Serving and frontend:** Pydantic validation, `/health`, mode-specific prediction routes, OpenAPI docs, one Streamlit app with the two modes and the PRD dashboard sections.
- **Explainability:** global/local SHAP and per-session LIME. Pipeline models use a categorical-safe permutation SHAP path. Actual saved artifacts and the API were smoke-tested.
- **Delivery:** uv lock/dependencies, separate Dockerfiles, Compose, CI lint/format/test/build workflow, MLflow logging/registration, model card, diagrams, deployment notes, and project tests.

## New model results

The untuned run is `20261229T052343Z`; tuned runs are `20261229T053133Z` and `20261229T054430Z`. Full six-model/two-variant rows, predictions, metrics, feature-importance views, class reports, and artifacts are saved under matching timestamps in `reports/experiments/` and `models/experiments/`. The two tuned runs had matching results. The Streamlit comparison section reads the latest run.

| PageValues variant | CV-selected model | CV PR-AUC mean ± SD | Holdout PR-AUC | Holdout ROC-AUC | Threshold | Purchase F1 |
|---|---|---:|---:|---:|---:|---:|
| Included | CatBoost | 0.8478 ± 0.0162 | 0.8635 | 0.9721 | 0.690 | 0.7933 |
| Excluded | Logistic Regression | 0.5373 ± 0.0220 | 0.5542 | 0.8479 | 0.595 | 0.5478 |

The tuned with-PageValues CatBoost was registered as `PurchaseIntentBest`, version 3. Its holdout PR-AUC is slightly higher than the supplied with-PageValues artifact (0.8635 vs 0.8628), while the new no-PageValues candidate is slightly below the supplied one (0.5542 vs 0.5558). The supplied app artifacts remain in use because the margin is small and the same holdout was used to compare many candidates; independent validation is appropriate before promotion.

The supplied app results remain preserved: with PageValues PR-AUC 0.8628 / purchase F1 0.7868; without PageValues PR-AUC 0.5558 / purchase F1 0.5523. Thresholds optimize development F1, not business value. Intervention costs and conversion value were not provided.

## Verification performed

- **14 tests passed** in the locked uv project environment.
- Ruff lint and Black format checks passed.
- Python compilation passed.
- All four notebooks executed and output-retaining notebooks were generated.
- A logistic-regression smoke fit passed through the shared preprocessing pipeline.
- Both supplied artifacts returned real predictions. SHAP and LIME each returned eight local contributions for both modes; global SHAP returned feature summaries for both variants.
- FastAPI `/health` and full-session prediction returned HTTP 200; the prediction response included successful SHAP status and eight contributions.
- The untuned run and both tuned 12-candidate runs completed. MLflow logged the runs and registered the tuned CV-selected candidate (version 3).

## Remaining work and limits

- `docker compose config` passes. Docker image builds and Compose startup could not be run because the Docker Desktop daemon was not running. The hosted GitHub Actions workflow has not been run.
- No live AWS deployment or screen-recorded demo is included.
- The new candidate’s small holdout gain should be checked on independent data before changing the app’s supplied artifacts.
- No calibration, external validation, causal impact, drift, or fairness study is provided.
- A business-value threshold cannot be computed until intervention cost and conversion-value assumptions are supplied.
