"""Inference helper. Given a model artifact + preprocessor, produce predictions."""

import argparse
import json
import sys

import joblib
import pandas as pd


class ChurnPredictor(object):
    """Loads model + preprocessor once, scores DataFrames or single records."""

    def __init__(self, model_path, preprocessor_path):
        self.model = joblib.load(model_path)
        self.pre = joblib.load(preprocessor_path)

    def predict_df(self, df, threshold=0.5):
        # drop columns the preprocessor doesn't know - prevents KeyError if caller
        # passes the original csv with customerID and Churn still attached
        keep = [c for c in df.columns if c not in ("customerID", "Churn")]
        Xt = self.pre.transform(df[keep])
        proba = self.model.predict_proba(Xt)[:, 1]
        labels = (proba >= threshold).astype(int)
        return labels, proba

    def predict_one(self, record):
        df = pd.DataFrame([record])
        labels, proba = self.predict_df(df)
        return int(labels[0]), float(proba[0])


def main():
    ap = argparse.ArgumentParser(description="batch score a CSV of records")
    ap.add_argument("--model", default="models/churn_xgb.pkl")
    ap.add_argument("--preprocessor", default="models/preprocessor.pkl")
    ap.add_argument("--input", required=True, help="csv of customer records")
    ap.add_argument("--output", default="-", help="csv path or - for stdout")
    args = ap.parse_args()

    p = ChurnPredictor(args.model, args.preprocessor)
    df = pd.read_csv(args.input)
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])
    if "customerID" in df.columns:
        ids = df["customerID"]
        feats = df.drop(columns=["customerID"])
    else:
        ids = pd.Series(range(len(df)), name="customerID")
        feats = df
    labels, proba = p.predict_df(feats)
    out = pd.DataFrame({"customerID": ids, "churn": labels, "probability": proba})
    if args.output == "-":
        out.to_csv(sys.stdout, index=False)
    else:
        out.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
