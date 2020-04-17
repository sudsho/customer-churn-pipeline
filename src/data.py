"""Data loading utilities."""

import os
import logging

import pandas as pd

log = logging.getLogger(__name__)


REQUIRED_COLS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "Churn",
]


def load_csv(path):
    """Load the IBM Telco churn CSV from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError("dataset not found at %s" % path)
    df = pd.read_csv(path)
    log.info("loaded %d rows, %d cols from %s", len(df), df.shape[1], path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError("missing required cols: %s" % missing)
    return df
