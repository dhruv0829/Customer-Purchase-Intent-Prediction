"""Cached SHAP and LIME explanations for the saved CatBoost variants."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from backend.inference import ROOT, load_artifact

CATEGORICAL = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]


def _frame(mode: str, payload: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{name: payload[name] for name in load_artifact(mode)["feature_columns"]}])


@lru_cache(maxsize=2)
def _background(mode: str) -> pd.DataFrame:
    data = pd.read_csv(ROOT / "data" / "ecommerce_sessions.csv")
    features = load_artifact(mode)["feature_columns"]
    # A fixed, representative background keeps local explanation calls repeatable and fast.
    return (
        data.loc[:, features].sample(n=min(120, len(data)), random_state=17).reset_index(drop=True)
    )


@lru_cache(maxsize=2)
def _category_values(mode: str) -> dict[str, list[Any]]:
    background = _background(mode)
    return {
        name: sorted(background[name].dropna().unique().tolist(), key=str)
        for name in CATEGORICAL
        if name in background
    }


def _lime_matrix(frame: pd.DataFrame, mode: str) -> np.ndarray:
    """Encode categories as stable integer codes for LIME's numeric sampler."""
    encoded = frame.copy()
    values = _category_values(mode)
    for name, categories in values.items():
        lookup = {str(value): index for index, value in enumerate(categories)}
        encoded[name] = encoded[name].map(lambda value: lookup[str(value)]).astype(float)
    return encoded.to_numpy(dtype=float)


def _shap_matrix(frame: pd.DataFrame, mode: str) -> np.ndarray:
    """Encode categories numerically so permutation SHAP can compute feature swaps."""
    encoded = frame.copy()
    category_values = _category_values(mode)
    for name, categories in category_values.items():
        lookup = {str(value): index for index, value in enumerate(categories)}
        encoded[name] = encoded[name].map(lambda value: lookup[str(value)]).astype(float)
    return encoded.to_numpy(dtype=float)


@lru_cache(maxsize=2)
def _lime_explainer(mode: str):
    from lime.lime_tabular import LimeTabularExplainer

    background = _background(mode)
    feature_names = list(background.columns)
    categorical_indices = [i for i, name in enumerate(feature_names) if name in CATEGORICAL]
    category_values = _category_values(mode)
    categorical_names = {
        i: {code: str(value) for code, value in enumerate(category_values[feature_names[i]])}
        for i in categorical_indices
    }
    return LimeTabularExplainer(
        _lime_matrix(background, mode),
        feature_names=feature_names,
        class_names=["No purchase", "Purchase"],
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        discretize_continuous=True,
        random_state=17,
        mode="classification",
    )


@lru_cache(maxsize=2)
def _permutation_explainer(mode: str):
    """Build and cache a categorical-safe explainer around the complete pipeline."""
    import shap

    artifact = load_artifact(mode)
    model = artifact["model"]
    features = list(artifact["feature_columns"])
    # A compact fixed background keeps each model-agnostic local explanation responsive.
    raw_background = _background(mode).sample(n=min(16, len(_background(mode))), random_state=17)
    background = _shap_matrix(raw_background, mode)
    reference = _background(mode)
    category_values = _category_values(mode)

    def purchase_probability(values):
        sample = pd.DataFrame(values, columns=features)
        for name, choices in category_values.items():
            indices = sample[name].astype(float).round().astype(int).clip(0, len(choices) - 1)
            sample[name] = indices.map(lambda index: choices[index])
        for name in features:
            dtype = reference[name].dtype
            if pd.api.types.is_bool_dtype(dtype):
                sample[name] = sample[name].astype(bool)
            elif pd.api.types.is_integer_dtype(dtype):
                sample[name] = pd.to_numeric(sample[name]).round().astype(dtype)
            elif pd.api.types.is_numeric_dtype(dtype):
                sample[name] = pd.to_numeric(sample[name]).astype(dtype)
            elif name in CATEGORICAL:
                sample[name] = sample[name].astype(dtype)
        return np.asarray(model.predict_proba(sample))[:, 1]

    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.PermutationExplainer(purchase_probability, masker), len(features)


def _model_agnostic_shap(mode: str, frame: pd.DataFrame):
    """Explain a pipeline by calling its full predict_proba path."""
    explainer, feature_count = _permutation_explainer(mode)
    explanation = explainer(_shap_matrix(frame, mode), max_evals=2 * feature_count + 1, silent=True)
    return np.asarray(explanation.values)


def explain_local(mode: str, payload: dict[str, Any], method: str = "shap") -> dict[str, Any]:
    """Return additive local contributions or an explicit explanation error."""
    artifact = load_artifact(mode)
    model = artifact["model"]
    row = _frame(mode, payload)
    features = list(artifact["feature_columns"])
    try:
        if method == "shap":
            import shap
            from sklearn.pipeline import Pipeline

            if isinstance(model, Pipeline):
                values = _model_agnostic_shap(mode, row)[0]
                method_name = "SHAP PermutationExplainer (pipeline)"
            else:
                explainer = shap.TreeExplainer(model)
                values = explainer.shap_values(row)
                if isinstance(values, list):
                    values = values[1]
                values = np.asarray(values)
                if values.ndim == 3:
                    values = values[0, :, 1]
                elif values.ndim == 2:
                    values = values[0]
                else:
                    raise ValueError(f"Unexpected SHAP result shape: {values.shape}")
                method_name = "SHAP TreeExplainer"
            ranked = sorted(
                zip(features, values.astype(float)), key=lambda item: abs(item[1]), reverse=True
            )[:8]
            return {
                "method": method_name,
                "status": "ok",
                "contributions": [
                    {"feature": name, "contribution": float(value)} for name, value in ranked
                ],
            }
        if method == "lime":
            explainer = _lime_explainer(mode)
            category_values = _category_values(mode)

            def predict_fn(values):
                frame = pd.DataFrame(values, columns=features)
                for name, choices in category_values.items():
                    indices = (
                        frame[name].astype(float).round().astype(int).clip(0, len(choices) - 1)
                    )
                    frame[name] = indices.map(lambda index: choices[index])
                return model.predict_proba(frame)

            explanation = explainer.explain_instance(
                _lime_matrix(row, mode)[0], predict_fn, num_features=8
            )
            return {
                "method": "LIME Tabular",
                "status": "ok",
                "contributions": [
                    {"feature": name, "contribution": float(value)}
                    for name, value in explanation.as_list(label=1)
                ],
            }
        raise ValueError("method must be 'shap' or 'lime'")
    except (
        Exception
    ) as exc:  # Explainability failures must be visible, never converted into fake values.
        return {
            "method": method.upper(),
            "status": f"unavailable: {type(exc).__name__}: {exc}",
            "contributions": [],
        }


@lru_cache(maxsize=2)
def global_importance(mode: str) -> dict[str, Any]:
    """Compute a cached SHAP global importance summary from a fixed sample."""
    artifact = load_artifact(mode)
    frame = _background(mode)
    try:
        import shap
        from sklearn.pipeline import Pipeline

        if isinstance(artifact["model"], Pipeline):
            frame = frame.sample(n=min(40, len(frame)), random_state=17)
            values = _model_agnostic_shap(mode, frame)
        else:
            values = shap.TreeExplainer(artifact["model"]).shap_values(frame)
            if isinstance(values, list):
                values = values[1]
            values = np.asarray(values)
            if values.ndim == 3:
                values = values[:, :, 1]
        importance = np.abs(values).mean(axis=0)
        ranked = sorted(zip(frame.columns, importance), key=lambda x: float(x[1]), reverse=True)
        return {
            "status": "ok",
            "items": [{"feature": str(n), "importance": float(v)} for n, v in ranked],
        }
    except Exception as exc:
        return {"status": f"unavailable: {type(exc).__name__}: {exc}", "items": []}
