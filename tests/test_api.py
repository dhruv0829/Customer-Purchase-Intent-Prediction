"""Route tests ensure schemas and mode dispatch stay separate."""

from fastapi.testclient import TestClient

import backend.main as api

BASE = {
    "Administrative": 1,
    "Administrative_Duration": 10.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 10,
    "ProductRelated_Duration": 200.0,
    "BounceRates": 0.02,
    "ExitRates": 0.04,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def test_health_reports_two_loaded_variants(monkeypatch):
    monkeypatch.setattr(
        api,
        "load_artifact",
        lambda mode: {
            "model": object(),
            "threshold": 0.5,
            "feature_columns": ["PageValues"] if mode == "full_session" else ["x"],
        },
    )
    with TestClient(api.app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["loaded_variants"] == ["without_pagevalues", "with_pagevalues"]


def test_routes_dispatch_to_matching_modes(monkeypatch):
    seen = []

    def fake_predict(mode, payload):
        seen.append((mode, payload))
        return api.PredictionResponse(
            model_variant="with_pagevalues" if mode == "full_session" else "without_pagevalues",
            purchase_probability=0.8,
            threshold=0.6,
            predicted_purchase=True,
            likelihood_band="Higher estimated likelihood",
            explanation_method="test",
            explanation_status="ok",
            explanation=[],
        )

    monkeypatch.setattr(api, "_predict", fake_predict)
    monkeypatch.setattr(
        api,
        "load_artifact",
        lambda mode: {
            "model": object(),
            "threshold": 0.5,
            "feature_columns": ["PageValues"] if mode == "full_session" else ["x"],
        },
    )
    with TestClient(api.app) as client:
        early = client.post("/predict/realtime", json=BASE)
        later = client.post("/predict/full-session", json={**BASE, "PageValues": 5.0})
    assert early.status_code == later.status_code == 200
    assert [mode for mode, _ in seen] == ["realtime", "full_session"]
    assert "PageValues" not in seen[0][1]
    assert seen[1][1]["PageValues"] == 5.0


def test_realtime_route_rejects_pagevalues_and_full_route_requires_it(monkeypatch):
    monkeypatch.setattr(
        api,
        "load_artifact",
        lambda mode: {
            "model": object(),
            "threshold": 0.5,
            "feature_columns": ["PageValues"] if mode == "full_session" else ["x"],
        },
    )
    with TestClient(api.app) as client:
        early = client.post("/predict/realtime", json={**BASE, "PageValues": 5.0})
        later = client.post("/predict/full-session", json=BASE)
    assert early.status_code == 422
    assert later.status_code == 422
