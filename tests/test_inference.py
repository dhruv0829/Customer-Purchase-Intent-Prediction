"""Tests for mode-to-model routing and result shape."""

import numpy as np
import pytest

import backend.inference as inference
import backend.explainability as explainability


class DummyModel:
    def predict_proba(self, frame):
        return np.array([[0.2, 0.8]])


def fake_artifact(mode):
    features = ["x", "PageValues"] if mode == "full_session" else ["x"]
    return {"model": DummyModel(), "threshold": 0.6, "feature_columns": features}


def test_realtime_uses_its_mode_and_threshold(monkeypatch):
    monkeypatch.setattr(inference, "load_artifact", fake_artifact)
    result = inference.score_session("realtime", {"x": 1})
    assert result["model_variant"] == "without_pagevalues"
    assert result["threshold"] == 0.6
    assert result["predicted_purchase"] is True


def test_full_session_requires_pagevalues(monkeypatch):
    monkeypatch.setattr(inference, "load_artifact", fake_artifact)
    with pytest.raises(ValueError, match="requires PageValues"):
        inference.score_session("full_session", {"x": 1})


def test_realtime_rejects_pagevalues(monkeypatch):
    monkeypatch.setattr(inference, "load_artifact", fake_artifact)
    with pytest.raises(ValueError, match="does not accept PageValues"):
        inference.score_session("realtime", {"x": 1, "PageValues": 3})


def test_shap_matrix_encodes_string_and_boolean_categories(monkeypatch):
    monkeypatch.setattr(
        explainability,
        "_category_values",
        lambda mode: {"Month": ["Feb", "Nov"], "Weekend": [False, True]},
    )
    import pandas as pd

    encoded = explainability._shap_matrix(
        pd.DataFrame([{"Month": "Nov", "Weekend": True, "Count": 3}]), "realtime"
    )
    assert encoded.tolist() == [[1.0, 1.0, 3.0]]
