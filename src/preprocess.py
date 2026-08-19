"""Preprocessing for the IBM Telco Customer Churn dataset."""

import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

log = logging.getLogger(__name__)


# columns we drop because they are identifiers / not useful
DROP_COLS = ["customerID"]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

TARGET_COL = "Churn"


def clean(df):
    """Basic cleaning. TotalCharges has stray spaces in IBM's CSV; coerce to float.

    Also normalises whitespace in object cols and casts SeniorCitizen to int (some
    splits leave it as string).
    """
    df = df.copy()
    if "TotalCharges" in df.columns:
        # the source csv ships some "" values that pandas reads as object dtype
        df["TotalCharges"] = (
            df["TotalCharges"].astype(str).str.strip().replace({"": None})
        )
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        median = df["TotalCharges"].median()
        df["TotalCharges"] = df["TotalCharges"].fillna(median)
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])
    return df


def encode_target(y):
    """Yes/No -> 1/0. Handles whitespace and case."""
    return (y.astype(str).str.strip().str.lower() == "yes").astype(int)


def encode_features_for_inference(df):
    """Drop id + target if present so inference frames work uniformly."""
    df = df.copy()
    for col in ("customerID", TARGET_COL):
        if col in df.columns:
            df = df.drop(columns=[col])
    return df


def split_xy(df, target=TARGET_COL):
    """Return (X, y). Target gets encoded to 0/1."""
    if target not in df.columns:
        raise KeyError("target col %r not in dataframe" % target)
    y = encode_target(df[target])
    X = df.drop(columns=[target])
    return X, y


def build_preprocessor():
    """Column transformer: scale numerics, one-hot encode categoricals.

    Returns an unfitted sklearn ColumnTransformer.
    """
    num_pipe = StandardScaler()
    # handle_unknown='ignore' so a never-seen category at predict time doesn't blow up
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_COLS),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )
    return pre
