"""Tests for the model factory."""

from xgboost import XGBClassifier

from src.model import build_model


def test_build_model_defaults():
    m = build_model()
    assert isinstance(m, XGBClassifier)
    # default n_estimators wired through
    assert m.n_estimators == 200


def test_build_model_overrides():
    m = build_model({"n_estimators": 50, "max_depth": 3})
    assert m.n_estimators == 50
    assert m.max_depth == 3
