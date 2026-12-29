"""Strict mode-specific loading and scoring of the saved model artifacts."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = {
    "realtime": ROOT / "models" / "purchase_intent_model_without_pagevalues_app.joblib",
    "full_session": ROOT / "models" / "purchase_intent_model_with_pagevalues_app.joblib",
}


@lru_cache(maxsize=2)
def load_artifact(mode: str) -> dict[str, Any]:
    """Load and validate a saved model artifact once for each mode."""
    if mode not in MODEL_FILES:
        raise ValueError(f"Unknown prediction mode: {mode}")
    path = MODEL_FILES[mode]
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    artifact = joblib.load(path)
    required = {"model", "threshold", "feature_columns"}
    if not required.issubset(artifact):
        raise ValueError(f"{path.name} lacks required keys: {sorted(required - set(artifact))}")
    has_page_values = "PageValues" in artifact["feature_columns"]
    if has_page_values != (mode == "full_session"):
        raise ValueError(f"{path.name} feature list does not match mode {mode}")
    return artifact


def score_session(mode: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Run exactly one matching model on the expected feature set."""
    artifact = load_artifact(mode)
    features = list(artifact["feature_columns"])
    if mode == "realtime" and "PageValues" in payload:
        raise ValueError("Real-time prediction does not accept PageValues")
    if mode == "full_session" and "PageValues" not in payload:
        raise ValueError("Full-session prediction requires PageValues")
    missing = [name for name in features if name not in payload]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")
    frame = pd.DataFrame([{name: payload[name] for name in features}], columns=features)
    probability = float(artifact["model"].predict_proba(frame)[0, 1])
    threshold = float(artifact["threshold"])
    return {
        "mode": mode,
        "model_variant": "with_pagevalues" if mode == "full_session" else "without_pagevalues",
        "purchase_probability": probability,
        "threshold": threshold,
        "predicted_purchase": probability >= threshold,
        "likelihood_band": (
            "Higher estimated likelihood"
            if probability >= 0.7
            else (
                "Moderate estimated likelihood"
                if probability >= 0.3
                else "Lower estimated likelihood"
            )
        ),
    }
