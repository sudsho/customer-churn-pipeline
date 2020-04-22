"""Test the ChurnPredictor end-to-end with a model trained on a small slice."""

import os
import tempfile

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.model import build_model
from src.predict import ChurnPredictor
from src.preprocess import build_preprocessor, clean, split_xy


def _train_tiny(df):
    df2 = clean(df)
    X, y = split_xy(df2)
    pre = build_preprocessor()
    Xt = pre.fit_transform(X)
    m = build_model({"n_estimators": 10, "max_depth": 2})
    m.fit(Xt, y)
    return m, pre


def test_predict_one_returns_label_and_proba(small_df):
    # extend df with non-yes target to avoid single-class fit
    df = pd.concat([small_df, small_df], ignore_index=True)
    m, pre = _train_tiny(df)

    with tempfile.TemporaryDirectory() as tmp:
        mp = os.path.join(tmp, "m.pkl")
        pp = os.path.join(tmp, "p.pkl")
        joblib.dump(m, mp)
        joblib.dump(pre, pp)

        cp = ChurnPredictor(mp, pp)
        record = small_df.iloc[0].drop(["customerID", "Churn"]).to_dict()
        label, proba = cp.predict_one(record)
        assert label in (0, 1)
        assert 0.0 <= proba <= 1.0


def test_predict_df_strips_id_and_target(small_df):
    df = pd.concat([small_df, small_df], ignore_index=True)
    m, pre = _train_tiny(df)
    with tempfile.TemporaryDirectory() as tmp:
        mp = os.path.join(tmp, "m.pkl")
        pp = os.path.join(tmp, "p.pkl")
        joblib.dump(m, mp)
        joblib.dump(pre, pp)
        cp = ChurnPredictor(mp, pp)
        # pass df WITH customerID and Churn - should not raise
        labels, proba = cp.predict_df(small_df)
        assert len(labels) == len(small_df)
        assert len(proba) == len(small_df)
