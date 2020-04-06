"""Preprocessing for the IBM Telco Customer Churn dataset."""

import logging

import numpy as np
import pandas as pd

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
    """Basic cleaning. TotalCharges has stray spaces in IBM's CSV; coerce to float."""
    df = df.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    for col in DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])
    return df


def encode_target(y):
    """Yes/No -> 1/0."""
    return (y.astype(str).str.strip().str.lower() == "yes").astype(int)
