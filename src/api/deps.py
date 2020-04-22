"""FastAPI dependencies / shared singletons."""

import os

from src.predict import ChurnPredictor


_predictor = None


def get_predictor():
    """Lazy-load the predictor on first request."""
    global _predictor
    if _predictor is None:
        model_path = os.environ.get("MODEL_PATH", "models/churn_xgb.pkl")
        pre_path = os.environ.get("PREPROCESSOR_PATH", "models/preprocessor.pkl")
        if not os.path.exists(model_path):
            raise RuntimeError("model artifact missing at %s" % model_path)
        _predictor = ChurnPredictor(model_path, pre_path)
    return _predictor


def reset_predictor():
    """Clear the cached predictor - used in tests."""
    global _predictor
    _predictor = None
