"""FastAPI app for serving churn predictions."""

import logging
import os

from fastapi import FastAPI, HTTPException

from src.api.schemas import CustomerRecord, PredictionResponse
from src.predict import ChurnPredictor

log = logging.getLogger(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "models/churn_xgb.pkl")
PRE_PATH = os.environ.get("PREPROCESSOR_PATH", "models/preprocessor.pkl")

app = FastAPI(title="customer-churn-pipeline", version="0.1.0")

_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError("model artifact missing at %s" % MODEL_PATH)
        _predictor = ChurnPredictor(MODEL_PATH, PRE_PATH)
    return _predictor


@app.get("/health")
def health():
    """Liveness/readiness check. Returns 'ok' once the predictor can be loaded."""
    ready = os.path.exists(MODEL_PATH)
    return {"status": "ok", "model_ready": ready}


@app.post("/predict", response_model=PredictionResponse)
def predict(record: CustomerRecord):
    try:
        p = get_predictor()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
    label, proba = p.predict_one(record.dict())
    return PredictionResponse(
        churn=label,
        probability=proba,
        model_version=os.environ.get("MODEL_VERSION", "0.1.0"),
    )


@app.get("/metrics")
def metrics():
    """Return latest training metrics dumped by train.py."""
    import json
    metrics_path = os.environ.get("METRICS_PATH", "artifacts/metrics.json")
    if not os.path.exists(metrics_path):
        return {"available": False}
    try:
        with open(metrics_path, "r") as f:
            data = json.load(f)
    except (ValueError, OSError) as e:
        log.warning("metrics file unreadable: %s", e)
        return {"available": False, "error": "unreadable"}
    return {"available": True, "metrics": data}
