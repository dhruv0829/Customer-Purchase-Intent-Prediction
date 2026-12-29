# Historical Backend and Frontend Implementation Prompt

> This was the original implementation prompt. The project owner requested `backend/` and `frontend/` folders, so the completed application follows that layout. See `reports/project_completion_report.md` for current implementation and verification status.

Act as a senior machine-learning application engineer. Continue this existing E-Commerce Purchase-Intent Prediction project. Read `Purchase_Intent_XAI_PRD inf.docx` as the project requirements reference. Preserve measured results and artifacts; never promise perfect predictions.

## Product shape: one frontend with two interfaces

Build **one frontend application with two distinct prediction interfaces**, not two separate frontend apps:

- **Real-time session scoring:** predicts from features available during an active visit. It must not include, request, or pass `PageValues`.
- **Full-session scoring:** predicts after `PageValues` is available and must use the model trained with that feature.

Make the modes distinct in UI navigation, endpoint paths, schemas, request logs, and response metadata. Never silently substitute one model for another. Each mode must send only its own feature set to the corresponding saved artifact.

## Existing project assets and baseline

Use the included `ecommerce_sessions.csv`, `data_dictionary.csv`, and PRD. The dataset has 12,000 sessions, 17 input features, binary target `Converted`, a 15.72% purchase rate, and no missing or exact duplicate rows. Treat `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, and `Weekend` as categorical. Integer-coded OS/browser/region/traffic fields are categories, not continuous quantities.

Use the existing class-weighted CatBoost pipelines:
- `purchase_intent_model_without_pagevalues_app.joblib`
- `purchase_intent_model_with_pagevalues_app.joblib`

Do not retrain inside the API or dashboard. Do not replace these with the tested SMOTENC variants, which scored lower. Preserve the saved feature lists and thresholds.

Holdout reference metrics:
- With PageValues: threshold 0.652379, PR-AUC 0.8628, ROC-AUC 0.9718, purchase precision 0.7076, recall 0.8859, F1 0.7868.
- Without PageValues: threshold 0.637711, PR-AUC 0.5558, ROC-AUC 0.8460, purchase precision 0.5101, recall 0.6021, F1 0.5523.

Thresholds maximize purchase F1 from development-only out-of-fold probabilities. They are not profit-optimized because intervention costs and conversion value were not supplied. State this clearly. Keep evaluation records intact.

## Backend requirements

Build a FastAPI service with typed Pydantic request and response schemas:
- `GET /health` reports readiness and loaded variants.
- `POST /predict/realtime` accepts a valid session payload without `PageValues` and uses only the no-PageValues model. Reject or forbid a PageValues field in this request.
- `POST /predict/full-session` requires `PageValues` and uses only the with-PageValues model.

Responses include model variant, purchase probability, saved threshold, predicted class, a clearly defined confidence description, and top contributing behaviors. Validate numeric ranges/categories, return useful 422 errors, and handle unknown categories consistently with the fitted pipeline. Log requests without personal identifiers. Load each model and cached explainer once at startup. Provide OpenAPI docs at `/docs`.

Implement SHAP global/local explanations and a per-session LIME view where technically sound for the fitted pipelines. Cache reusable explainers. Contributions must match the model used for that prediction. Do not fabricate feature contributions or describe raw probability as calibrated confidence. If a defensible explainer cannot support a pipeline, state the concrete limitation and implement a sound explanation path before displaying values.

## One Streamlit app with two distinct interfaces

Build a single Streamlit app with clear navigation/tabs for the two session-scoring interfaces above. Also include the PRD sections: overview, funnel/cohort analytics with interactive Plotly charts, model comparison, explainability, and system/performance metrics. Use `st.cache_resource` for models/explainers and `st.cache_data` for data. The dashboard reads saved artifacts and evaluation records; it never trains or resamples during app load or prediction. Label all holdout metrics as evaluation results.

The real-time interface must not render a PageValues input. The full-session interface must request it. Each interface displays probability, threshold, prediction, and a model-matched explanation. Add a concise feature-timing note so users understand why the two scores can differ.

## Engineering and delivery

Organize backend code under `src/` and the dashboard under `dashboard/`. Separate configuration, data validation, inference, explanations, and API schemas. Use a single typed config source, logging, type hints, docstrings, clear exceptions, and deterministic behavior. Use **uv** for Python environment and dependency management. Pin dependencies compatible with the saved model artifacts, and document the required Python version.

Add focused pytest tests for schema validation, both routes, model-mode selection, response shape, and invalid requests. Add Docker/Compose for the API and single Streamlit app, MLflow experiment logging, GitHub Actions lint/test/build workflow, `.gitignore`, `.dockerignore`, `.env.example`, and AWS-ready deployment notes without creating cloud resources or exposing secrets.

Update README with installation/run instructions, architecture, endpoint examples, the one-frontend/two-interface design, data and PageValues timing caveat, current metrics, explanation limits, and a truthful checklist of completed vs remaining PRD requirements. Add architecture and workflow diagrams under `docs/`. Keep report and prediction CSV records.

## Acceptance checks

- Exactly one Streamlit frontend has two clearly separated scoring interfaces.
- Real-time payload/UI excludes PageValues; full-session requires it.
- Each mode loads and calls only its matching saved artifact without retraining.
- `/health`, both prediction routes, validation, response shape, explanation path, and `/docs` work.
- Dashboard sections, interactive analytics, model comparison, and explanations are present.
- Tests, lint, and Docker Compose startup are documented and run successfully.
- No claim of production readiness, perfect performance, causal impact, calibrated confidence, or profit optimization without evidence.
