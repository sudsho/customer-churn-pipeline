"""FastAPI app for serving churn predictions."""

import logging
import os

from fastapi import FastAPI, HTTPException

from src.api.deps import get_predictor
from src.api.schemas import CustomerRecord, PredictionResponse

log = logging.getLogger(__name__)

app = FastAPI(title="customer-churn-pipeline", version="0.1.0")


@app.get("/health")
def health():
    """Liveness/readiness check. Returns 'ok' once the predictor can be loaded."""
    ready = os.path.exists(os.environ.get("MODEL_PATH", "models/churn_xgb.pkl"))
    return {"status": "ok", "model_ready": ready}


@app.post("/predict", response_model=PredictionResponse)
def predict(record: CustomerRecord):
    try:
        p = get_predictor()
    except Exception as e:
        log.exception("predictor init failed")
        raise HTTPException(status_code=503, detail=str(e))
    try:
        label, proba = p.predict_one(record.dict())
    except Exception as e:
        log.exception("scoring failed")
        raise HTTPException(status_code=500, detail="scoring error")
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
