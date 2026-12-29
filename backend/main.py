"""FastAPI application exposing the two saved purchase intent models."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.explainability import explain_local
from backend.inference import load_artifact, score_session
from backend.schemas import FullSessionRequest, PredictionResponse, RealtimeRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("purchase_intent")


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifact("realtime")
    load_artifact("full_session")
    logger.info("Loaded both saved model variants")
    yield


app = FastAPI(title="Purchase Intent Prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ready", "loaded_variants": ["without_pagevalues", "with_pagevalues"]}


def _predict(mode: str, payload: dict) -> PredictionResponse:
    result = score_session(mode, payload)
    explanation = explain_local(mode, payload, "shap")
    result.update(
        {
            "explanation_method": explanation["method"],
            "explanation_status": explanation["status"],
            "explanation": explanation["contributions"],
        }
    )
    logger.info("Prediction completed for variant=%s", result["model_variant"])
    return PredictionResponse(**result)


@app.post("/predict/realtime", response_model=PredictionResponse)
def predict_realtime(payload: RealtimeRequest) -> PredictionResponse:
    return _predict("realtime", payload.model_dump())


@app.post("/predict/full-session", response_model=PredictionResponse)
def predict_full_session(payload: FullSessionRequest) -> PredictionResponse:
    return _predict("full_session", payload.model_dump())
