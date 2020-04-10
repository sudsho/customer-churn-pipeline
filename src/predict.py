"""Inference helper. Given a model artifact + preprocessor, produce predictions."""

import joblib
import pandas as pd


class ChurnPredictor(object):
    """Loads model + preprocessor once, scores DataFrames or single records."""

    def __init__(self, model_path, preprocessor_path):
        self.model = joblib.load(model_path)
        self.pre = joblib.load(preprocessor_path)

    def predict_df(self, df):
        Xt = self.pre.transform(df)
        proba = self.model.predict_proba(Xt)[:, 1]
        labels = (proba >= 0.5).astype(int)
        return labels, proba

    def predict_one(self, record):
        df = pd.DataFrame([record])
        labels, proba = self.predict_df(df)
        return int(labels[0]), float(proba[0])
