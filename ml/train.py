"""Train and compare six classifiers with leak-free folds and development thresholds.

Existing app artifacts and holdout records are never overwritten. A run writes new
artifacts beneath models/experiments/<run_id> and new evaluation files under reports/.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from ml.config import CATEGORICAL_COLUMNS, CONFIG
from ml.data import load_sessions
from ml.features import BehavioralFeatureEngineer
from ml.reporting import write_classification_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


def make_estimators(positive_weight: float, tune: bool = False) -> dict:
    """Construct six imbalance-aware estimators; boosting dependencies load lazily."""
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier

    models = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1500, random_state=CONFIG.random_seed
        ),
        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced", min_samples_leaf=5, random_state=CONFIG.random_seed
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=CONFIG.random_seed,
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300 if not tune else 450,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=positive_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=CONFIG.random_seed,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Install the pinned xgboost dependency to train the six-model suite"
        ) from exc
    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=300 if not tune else 450,
            learning_rate=0.05,
            num_leaves=24,
            class_weight="balanced",
            verbosity=-1,
            random_state=CONFIG.random_seed,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Install the pinned lightgbm dependency to train the six-model suite"
        ) from exc
    try:
        from catboost import CatBoostClassifier

        models["CatBoost"] = CatBoostClassifier(
            iterations=400 if not tune else 600,
            depth=6,
            learning_rate=0.05,
            auto_class_weights="Balanced",
            verbose=False,
            allow_writing_files=False,
            random_seed=CONFIG.random_seed,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Install the pinned catboost dependency to train the six-model suite"
        ) from exc
    return models


def build_pipeline(estimator, raw_features: list[str]) -> Pipeline:
    """Create a single reusable pipeline; all transforms fit within each CV fold."""
    engineered = BehavioralFeatureEngineer().fit_transform(pd.DataFrame(columns=raw_features))
    engineered_columns = list(engineered.columns)
    categorical = [name for name in CATEGORICAL_COLUMNS if name in engineered_columns]
    numeric = [name for name in engineered_columns if name not in categorical]
    prep = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scale", RobustScaler())]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [("behavior", BehavioralFeatureEngineer()), ("preprocess", prep), ("classifier", estimator)]
    )


def best_f1_threshold(y_true, probabilities: np.ndarray) -> float:
    """Select threshold on development-only out-of-fold probabilities."""
    values = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y_true, probabilities >= threshold, zero_division=0) for threshold in values]
    return float(values[int(np.argmax(scores))])


def out_of_fold_scores(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold):
    """Return OOF probabilities and per-fold PR-AUC/ROC-AUC for development data."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    probabilities = np.zeros(len(y), dtype=float)
    pr_scores, roc_scores = [], []
    target = y.to_numpy()
    for train_indices, valid_indices in cv.split(X, target):
        fold_model = clone(pipeline)
        fold_model.fit(X.iloc[train_indices], target[train_indices])
        fold_probabilities = fold_model.predict_proba(X.iloc[valid_indices])[:, 1]
        probabilities[valid_indices] = fold_probabilities
        fold_target = target[valid_indices]
        pr_scores.append(average_precision_score(fold_target, fold_probabilities))
        roc_scores.append(roc_auc_score(fold_target, fold_probabilities))
    cv_summary = {
        "cv_pr_auc_mean": float(np.mean(pr_scores)),
        "cv_pr_auc_std": float(np.std(pr_scores)),
        "cv_roc_auc_mean": float(np.mean(roc_scores)),
        "cv_roc_auc_std": float(np.std(roc_scores)),
    }
    return probabilities, cv_summary


def score_model(y_true, probabilities: np.ndarray, threshold: float) -> dict:
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "purchase_precision": float(precision_score(y_true, predicted, zero_division=0)),
        "purchase_recall": float(recall_score(y_true, predicted, zero_division=0)),
        "purchase_f1": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def tune_pipeline(name: str, pipeline: Pipeline, X, y) -> tuple[Pipeline, float, float]:
    """Tune a small, deterministic candidate set using training-only CV."""
    candidates = {
        "LogisticRegression": {"classifier__C": [0.1, 0.5, 1.0, 3.0, 10.0]},
        "DecisionTree": {
            "classifier__max_depth": [4, 7, 12, None],
            "classifier__min_samples_leaf": [2, 5, 10],
        },
        "RandomForest": {
            "classifier__n_estimators": [200, 300, 450],
            "classifier__max_depth": [None, 12, 20],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
        "XGBoost": {
            "classifier__max_depth": [3, 4, 6],
            "classifier__learning_rate": [0.03, 0.05, 0.1],
            "classifier__subsample": [0.8, 0.9, 1.0],
        },
        "LightGBM": {
            "classifier__num_leaves": [15, 24, 31],
            "classifier__learning_rate": [0.03, 0.05, 0.1],
        },
        "CatBoost": {
            "classifier__depth": [4, 6, 8],
            "classifier__learning_rate": [0.03, 0.05, 0.1],
        },
    }
    search = RandomizedSearchCV(
        pipeline,
        candidates[name],
        n_iter=min(5, len(next(iter(candidates[name].values())))),
        scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=CONFIG.random_seed),
        random_state=CONFIG.random_seed,
        n_jobs=1,
        refit=True,
    )
    search.fit(X, y)
    LOGGER.info("Selected %s tuning params: %s", name, search.best_params_)
    best_index = int(search.best_index_)
    return (
        search.best_estimator_,
        float(search.cv_results_["mean_test_score"][best_index]),
        float(search.cv_results_["std_test_score"][best_index]),
    )


def run_training(tune: bool = False) -> Path:
    """Train both PageValues variants, compare six models, and save a new run."""
    dataset = load_sessions()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = ROOT / "models" / "experiments" / run_id
    report_dir = ROOT / "reports" / "experiments"
    artifact_dir.mkdir(parents=True, exist_ok=False)
    report_dir.mkdir(parents=True, exist_ok=True)
    records, predictions, pipelines = [], [], {}

    for variant in ("without_pagevalues", "with_pagevalues"):
        raw_features = [column for column in dataset.columns if column != CONFIG.target]
        if variant == "without_pagevalues":
            raw_features.remove("PageValues")
        X = dataset[raw_features].copy()
        y = dataset[CONFIG.target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=CONFIG.test_size, random_state=CONFIG.random_seed, stratify=y
        )
        positive_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        estimators = make_estimators(positive_weight, tune=tune)
        cv = StratifiedKFold(CONFIG.cv_folds, shuffle=True, random_state=CONFIG.random_seed)
        for name, estimator in estimators.items():
            LOGGER.info("Training %s variant %s", name, variant)
            pipeline = build_pipeline(estimator, raw_features)
            if tune:
                fit_X, dev_X, fit_y, dev_y = train_test_split(
                    X_train,
                    y_train,
                    test_size=0.25,
                    random_state=CONFIG.random_seed,
                    stratify=y_train,
                )
                pipeline, cv_pr_auc_mean, cv_pr_auc_std = tune_pipeline(
                    name, pipeline, fit_X, fit_y
                )
                development_probabilities = pipeline.predict_proba(dev_X)[:, 1]
                threshold = best_f1_threshold(dev_y, development_probabilities)
                cv_summary = {
                    "cv_pr_auc_mean": cv_pr_auc_mean,
                    "cv_pr_auc_std": cv_pr_auc_std,
                    "cv_roc_auc_mean": None,
                    "cv_roc_auc_std": None,
                }
            else:
                oof, cv_summary = out_of_fold_scores(pipeline, X_train, y_train, cv)
                threshold = best_f1_threshold(y_train, oof)
            pipeline.fit(X_train, y_train)
            probabilities = pipeline.predict_proba(X_test)[:, 1]
            metric = score_model(y_test, probabilities, threshold)
            record = {"variant": variant, "model": name, **cv_summary, **metric}
            records.append(record)
            pipelines[(variant, name)] = pipeline
            predictions.extend(
                {
                    "variant": variant,
                    "model": name,
                    "row_index": int(index),
                    "actual": int(actual),
                    "probability": float(probability),
                    "predicted": int(probability >= threshold),
                }
                for index, actual, probability in zip(X_test.index, y_test, probabilities)
            )

    result_frame = pd.DataFrame(records).sort_values("pr_auc", ascending=False)
    result_frame.to_csv(report_dir / f"model_comparison_{run_id}.csv", index=False)
    result_frame.to_csv(report_dir / "model_comparison_latest.csv", index=False)
    prediction_frame = pd.DataFrame(predictions)
    prediction_frame.to_csv(report_dir / f"holdout_predictions_{run_id}.csv", index=False)
    prediction_frame.to_csv(report_dir / "holdout_predictions_latest.csv", index=False)
    write_classification_report(run_id)
    (report_dir / f"metrics_{run_id}.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    (report_dir / "metrics_latest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    best = result_frame.sort_values("cv_pr_auc_mean", ascending=False, na_position="last").iloc[0]
    best_key = (best["variant"], best["model"])
    best_pipeline = pipelines[best_key]
    feature_columns = [column for column in dataset.columns if column != CONFIG.target]
    if best["variant"] == "without_pagevalues":
        feature_columns.remove("PageValues")
    best_artifact = {
        "model": best_pipeline,
        "threshold": float(best["threshold"]),
        "feature_columns": feature_columns,
        "variant": str(best["variant"]),
        "model_name": str(best["model"]),
        "run_id": run_id,
    }
    joblib.dump(best_artifact, artifact_dir / "best_model.joblib")

    # Compare transformed-model importance with input-feature permutation importance.
    transformed = best_pipeline.named_steps["preprocess"].get_feature_names_out()
    classifier = best_pipeline.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        model_values = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        model_values = np.abs(np.asarray(classifier.coef_, dtype=float)[0])
    else:
        model_values = np.full(len(transformed), np.nan)
    internal = pd.DataFrame({"transformed_feature": transformed, "model_importance": model_values})
    permutation = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=CONFIG.random_seed,
        n_jobs=1,
    )
    input_importance = pd.DataFrame(
        {
            "input_feature": raw_features,
            "permutation_pr_auc_mean": permutation.importances_mean,
            "permutation_pr_auc_std": permutation.importances_std,
        }
    ).sort_values("permutation_pr_auc_mean", ascending=False)
    internal.to_csv(report_dir / f"model_feature_importance_{run_id}.csv", index=False)
    input_importance.to_csv(
        report_dir / f"permutation_feature_importance_{run_id}.csv", index=False
    )

    try:
        import mlflow
        from mlflow.models import infer_signature

        mlflow.set_experiment("purchase-intent-six-model-comparison")
        best_run_id = None
        metric_names = (
            "pr_auc",
            "roc_auc",
            "purchase_precision",
            "purchase_recall",
            "purchase_f1",
            "accuracy",
        )
        for record in records:
            is_best = (record["variant"], record["model"]) == best_key
            with mlflow.start_run(run_name=f"{record['model']}-{record['variant']}") as active_run:
                mlflow.log_param("model_family", record["model"])
                mlflow.log_param("variant", record["variant"])
                mlflow.log_param("threshold_from_oof_f1", record["threshold"])
                mlflow.log_metrics({key: float(record[key]) for key in metric_names})
                if is_best:
                    signature = infer_signature(
                        X_test.head(5), best_pipeline.predict_proba(X_test.head(5))
                    )
                    mlflow.sklearn.log_model(
                        best_pipeline, artifact_path="model", signature=signature
                    )
                    best_run_id = active_run.info.run_id
        if best_run_id:
            mlflow.register_model(f"runs:/{best_run_id}/model", "PurchaseIntentBest")
    except ImportError:
        LOGGER.warning("MLflow is unavailable; metrics and model artifact were saved locally")
    LOGGER.info("Saved new run under %s; prior app artifacts are untouched", artifact_dir)
    return artifact_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run a small randomized hyperparameter search for each classifier",
    )
    run_training(tune=parser.parse_args().tune)
