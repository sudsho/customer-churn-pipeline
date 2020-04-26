"""Tests for the FastAPI app using starlette TestClient."""

import os
import tempfile

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import deps as api_deps
from src.api.main import app
from src.model import build_model
from src.preprocess import build_preprocessor, clean, split_xy


@pytest.fixture
def trained_artifacts(small_df):
    df = pd.concat([small_df, small_df], ignore_index=True)
    df2 = clean(df)
    X, y = split_xy(df2)
    pre = build_preprocessor()
    Xt = pre.fit_transform(X)
    m = build_model({"n_estimators": 10, "max_depth": 2})
    m.fit(Xt, y)

    tmp = tempfile.mkdtemp()
    mp = os.path.join(tmp, "m.pkl")
    pp = os.path.join(tmp, "p.pkl")
    joblib.dump(m, mp)
    joblib.dump(pre, pp)
    return mp, pp


def test_health_no_model(tmp_path, monkeypatch):
    api_deps.reset_predictor()
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pkl"))
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_ready"] is False


def test_predict_returns_label(trained_artifacts, monkeypatch, sample_record):
    mp, pp = trained_artifacts
    monkeypatch.setenv("MODEL_PATH", mp)
    monkeypatch.setenv("PREPROCESSOR_PATH", pp)
    api_deps.reset_predictor()

    client = TestClient(app)
    r = client.post("/predict", json=sample_record)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["churn"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    # cleanup so other tests get a fresh state
    api_deps.reset_predictor()


def test_predict_validates_payload(monkeypatch):
    client = TestClient(app)
    r = client.post("/predict", json={"gender": "Female"})  # missing fields
    assert r.status_code == 422
