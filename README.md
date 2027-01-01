# E-Commerce Purchase Intent Prediction

The project is separated into a **backend** and a **frontend**. It has two saved model variants and one Streamlit frontend with two distinct prediction interfaces:

- **Real-time session scoring** does not request or send `PageValues`; it uses `models/purchase_intent_model_without_pagevalues_app.joblib`.
- **Full-session scoring** requires `PageValues`; it uses `models/purchase_intent_model_with_pagevalues_app.joblib`.

Each interface calls only its matching saved model. The app does not retrain models.

## Project layout

```text
backend/       FastAPI routes, request schemas, inference, SHAP/LIME
frontend/      One Streamlit app with both scoring interfaces and analytics
ml/            Validated data loading, feature engineering, six-model training
notebooks/     EDA, feature selection, modeling, and XAI notebooks
data/          Session dataset and data dictionary
models/        The two app artifacts plus separately versioned experiment models
reports/       Supplied holdout records, new experiment results, completion report
docs/          Architecture, workflow, deployment notes, and model card
tests/         Schema, inference, and API route tests
```

## Run locally

Use Python 3.10 or 3.11 and install `uv`. In PowerShell, `uv sync` installs the pinned dependencies and manages the project environment:

```powershell
uv sync --python 3.10
```

Run the single frontend:

```powershell
uv run streamlit run frontend/app.py
```

Run the API in another terminal:

```powershell
uv run uvicorn backend.main:app --reload
```

Frontend: `http://localhost:8501`. API docs: `http://localhost:8000/docs`. Health: `http://localhost:8000/health`.

Set `API_BASE_URL` in the frontend environment to send predictions and explanations to FastAPI. Without it, Streamlit uses the local saved models. Docker Compose sets it to the API service address automatically.

For Render, deploy `backend/Dockerfile` and `frontend/Dockerfile` as separate web services with the repository root as the build context. Set `API_BASE_URL` on the frontend service to the backend's HTTPS URL. See [deployment notes](docs/deployment.md).

## EDA and reproducible model comparison

Run the EDA notebook with `uv run jupyter notebook notebooks/01_eda.ipynb`. It uses the validated loader, checks balance and data quality, shows buyer/non-buyer behavior, month and special-day patterns, visitor cohorts, and numeric correlations, with a takeaway after each figure.

Train and compare Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, and CatBoost, with and without `PageValues`:

```powershell
uv run python -m ml.train
```

For randomized tuning of the candidate classifiers:

```powershell
uv run python -m ml.train --tune
```

The workflow fits preprocessing within stratified CV folds, selects thresholds from development probabilities, evaluates on a held-out split, and writes timestamped model artifacts, comparison metrics, predictions, and two feature-importance views. It never overwrites the supplied app artifacts. When MLflow is installed and reachable, it logs all runs and registers the best model.

Open the local MLflow run history with:

```powershell
uv run mlflow ui --host 127.0.0.1 --port 5000
```

## API

`POST /predict/realtime` accepts the session inputs without `PageValues`; extra fields are rejected. `POST /predict/full-session` requires `PageValues`. Both return model variant, probability, saved threshold, predicted class, a descriptive likelihood band, and SHAP explanation status/contributions. The API does not describe raw probability as calibrated confidence. See the interactive docs for complete request schemas.

## XAI and analytics

The Explainability section displays global mean absolute SHAP values for either model. Both prediction interfaces show a local SHAP explanation and offer an independent LIME explanation. Contributions describe model behavior, not causal effects. If an explainer cannot run for a saved artifact, the app reports the reason rather than filling in made-up values.

The same Streamlit app includes overview, funnel and cohort analytics, model comparison, and system metrics. It reads the included dataset and evaluation records and does not train models.

## Recorded holdout results

| Variant | Threshold | PR-AUC | ROC-AUC | Purchase precision | Purchase recall | Purchase F1 |
|---|---:|---:|---:|---:|---:|---:|
| With PageValues | 0.652379 | 0.8628 | 0.9718 | 0.7076 | 0.8859 | 0.7868 |
| Without PageValues | 0.637711 | 0.5558 | 0.8460 | 0.5101 | 0.6021 | 0.5523 |

These are historical holdout results, not guarantees. Thresholds were selected using development-set F1, not business value; intervention costs and conversion value were not supplied. PageValues may become available later in a visit, so the two variants represent different scoring moments.

## Docker and MLflow

```powershell
docker compose up --build
```

This starts the API and the single frontend. API port is 8000; frontend port is 8501. To log the original evaluation records to local MLflow without retraining, run `uv run python -m backend.log_evaluation`. AWS deployment notes are in `docs/deployment.md`; this project does not create cloud resources or include credentials.

## Checks

```powershell
uv run pytest -q
uv run python -m compileall -q backend frontend ml tests
```

## Completion report and limitations

See [reports/project_completion_report.md](reports/project_completion_report.md) for the PRD checklist and both completed six-model runs. The supplied app artifacts remain in use pending independent validation; the tuned candidate showed a small holdout PR-AUC edge with PageValues and a small decrease without it. Thresholds use development-set F1, not business value. No live AWS deployment or demo recording is included.
