"""Register the latest completed local training results without retraining."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import mlflow
from mlflow.models import infer_signature

from ml.data import load_sessions

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
METRIC_FIELDS = (
    "accuracy",
    "purchase_precision",
    "purchase_recall",
    "purchase_f1",
    "pr_auc",
    "roc_auc",
    "cv_pr_auc_mean",
    "cv_pr_auc_std",
    "cv_roc_auc_mean",
    "cv_roc_auc_std",
)


def main() -> None:
    reports = ROOT / "reports" / "experiments"
    metric_files = [
        path for path in reports.glob("metrics_*.json") if path.name != "metrics_latest.json"
    ]
    if not metric_files:
        raise FileNotFoundError("No timestamped training metrics found under reports/experiments")
    metrics_path = max(metric_files, key=lambda path: path.stat().st_mtime)
    run_id = metrics_path.stem.removeprefix("metrics_")
    records = json.loads(metrics_path.read_text(encoding="utf-8"))
    best = max(records, key=lambda row: row.get("cv_pr_auc_mean") or row["pr_auc"])
    artifact = joblib.load(ROOT / "models" / "experiments" / run_id / "best_model.joblib")
    data = load_sessions()
    features = artifact["feature_columns"]
    sample = data.loc[:, features].head(8)
    signature = infer_signature(sample, artifact["model"].predict_proba(sample))

    mlflow.set_experiment("purchase-intent-six-model-comparison")
    best_run_id = None
    for record in records:
        is_best = (record["variant"], record["model"]) == (best["variant"], best["model"])
        with mlflow.start_run(run_name=f"{record['model']}-{record['variant']}") as run:
            mlflow.log_param("model_family", record["model"])
            mlflow.log_param("variant", record["variant"])
            mlflow.log_param("run_id", run_id)
            mlflow.log_param("threshold_from_development_f1", record["threshold"])
            values = {
                name: float(record[name]) for name in METRIC_FIELDS if record.get(name) is not None
            }
            mlflow.log_metrics(values)
            if is_best:
                mlflow.sklearn.log_model(
                    artifact["model"], artifact_path="model", signature=signature
                )
                best_run_id = run.info.run_id
    if best_run_id:
        result = mlflow.register_model(f"runs:/{best_run_id}/model", "PurchaseIntentBest")
        LOGGER.info("Registered PurchaseIntentBest version %s", result.version)
    LOGGER.info("Logged all model records from training run %s", run_id)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
