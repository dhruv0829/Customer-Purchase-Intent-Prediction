"""Log the existing holdout evaluation records to MLflow without retraining."""

import json
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    records = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    mlflow.set_experiment("purchase-intent-holdout-reference")
    for record in records:
        with mlflow.start_run(run_name=record["variant"]):
            mlflow.log_param("model_family", record["model"])
            mlflow.log_param("variant", record["variant"])
            mlflow.log_param("threshold", record["threshold"])
            for key in (
                "accuracy",
                "purchase_precision",
                "purchase_recall",
                "purchase_f1",
                "pr_auc",
                "roc_auc",
            ):
                mlflow.log_metric(key, record[key])
            mlflow.set_tag("source", "existing holdout evaluation record; no retraining")
    print("Logged existing evaluation records to MLflow.")


if __name__ == "__main__":
    main()
