"""FastAPI app for serving churn predictions."""

import logging

from fastapi import FastAPI

log = logging.getLogger(__name__)

app = FastAPI(title="customer-churn-pipeline", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok"}
