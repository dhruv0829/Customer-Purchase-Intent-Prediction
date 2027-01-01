"""Use the deployed API when configured, or local models for standalone use."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _base_url() -> str:
    return os.environ.get("API_BASE_URL", "").strip().rstrip("/")


def _request(path: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(
        f"{_base_url()}{path}",
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"The prediction API returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError, ValueError) as exc:
        raise RuntimeError("Could not reach the prediction API. Check its Render status.") from exc


def score_with_shap(mode: str, row: dict) -> tuple[dict, dict]:
    if not _base_url():
        from backend.explainability import explain_local
        from backend.inference import score_session

        return score_session(mode, row), explain_local(mode, row, "shap")
    route = "full-session" if mode == "full_session" else "realtime"
    result = _request(f"/predict/{route}", row)
    explanation = {
        "method": result["explanation_method"],
        "status": result["explanation_status"],
        "contributions": result["explanation"],
    }
    return result, explanation


def lime_explanation(mode: str, row: dict) -> dict:
    if not _base_url():
        from backend.explainability import explain_local

        return explain_local(mode, row, "lime")
    route = "full-session" if mode == "full_session" else "realtime"
    return _request(f"/explain/lime/{route}", row)


def global_features(mode: str) -> dict:
    if not _base_url():
        from backend.explainability import global_importance

        return global_importance(mode)
    return _request(f"/explain/global/{mode}")
