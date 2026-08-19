"""Offline smoke test for customer-churn-pipeline.

Proves the whole thing works without any network access:

  1. get data -- use the bundled Telco CSV if present, else synthesize a
     churn-schema dataframe with a learnable label (no download, ever)
  2. assemble a real sklearn Pipeline (preprocessor + XGBClassifier)
  3. fit it and print accuracy / precision / recall / f1 / roc_auc
  4. score a single sample customer and assert a valid label + probability

Run:  python scripts/smoke.py   (or `make smoke`)
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

# make `import src...` work when run as a plain script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluate import compute_metrics
from src.model import build_model
from src.preprocess import build_preprocessor, clean, split_xy

BUNDLED_CSV = os.path.join("data", "Telco-Customer-Churn.csv")

# categorical vocabularies mirroring the IBM Telco schema
_YES_NO = ["Yes", "No"]
_CATS = {
    "gender": ["Female", "Male"],
    "Partner": _YES_NO,
    "Dependents": _YES_NO,
    "PhoneService": _YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": _YES_NO,
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


def synthesize_churn_df(n=2000, seed=42):
    """Build a Telco-churn-schema dataframe with a genuinely learnable label.

    Churn risk is driven by short tenure, month-to-month contracts, high monthly
    charges, electronic-check payment and fiber service -- the same signal the real
    dataset carries -- plus noise, so a model can learn but does not hit a trivial
    perfect score.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"customerID": ["S-%05d" % i for i in range(n)]})
    for col, vocab in _CATS.items():
        df[col] = rng.choice(vocab, size=n)
    df["SeniorCitizen"] = rng.integers(0, 2, size=n)
    df["tenure"] = rng.integers(0, 73, size=n)
    df["MonthlyCharges"] = np.round(rng.uniform(18.0, 120.0, size=n), 2)
    df["TotalCharges"] = np.round(
        df["MonthlyCharges"] * np.maximum(df["tenure"], 1) * rng.uniform(0.8, 1.1, size=n),
        2,
    )

    # linear risk score -> probability -> label
    z = (
        -1.0
        + 2.2 * (df["Contract"] == "Month-to-month")
        + 1.4 * (df["InternetService"] == "Fiber optic")
        + 1.1 * (df["PaymentMethod"] == "Electronic check")
        - 0.045 * df["tenure"]
        + 0.015 * (df["MonthlyCharges"] - 65.0)
        + rng.normal(0, 0.6, size=n)
    )
    prob = 1.0 / (1.0 + np.exp(-z))
    df["Churn"] = np.where(rng.uniform(size=n) < prob, "Yes", "No")
    return df


def get_data():
    if os.path.exists(BUNDLED_CSV):
        df = pd.read_csv(BUNDLED_CSV)
        print("[data] using bundled dataset: %s (%d rows)" % (BUNDLED_CSV, len(df)))
        return df, "bundled"
    df = synthesize_churn_df()
    print("[data] bundled CSV not found -- synthesized %d churn-schema rows (offline)" % len(df))
    return df, "synthetic"


def main():
    print("=" * 64)
    print("customer-churn-pipeline :: offline smoke")
    print("=" * 64)

    df, source = get_data()
    df = clean(df)
    X, y = split_xy(df)
    print("[data] churn rate: %.3f  (n=%d)" % (y.mean(), len(y)))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # a real sklearn Pipeline: preprocessing + model in one estimator
    pipe = Pipeline(
        steps=[
            ("pre", build_preprocessor()),
            ("clf", build_model({"n_estimators": 120, "max_depth": 4})),
        ]
    )

    print("[fit] training Pipeline(preprocessor + XGBClassifier) ...")
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_proba)
    print("[eval] test metrics:")
    for k, v in metrics.items():
        print("        %-10s %s" % (k, ("%.4f" % v) if v is not None else "n/a"))

    # sanity assertions on the fitted model
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["roc_auc"] is None or 0.0 <= metrics["roc_auc"] <= 1.0

    # score a single sample customer (high-risk profile)
    sample = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.50,
        "TotalCharges": 191.0,
    }
    sample_df = pd.DataFrame([sample])
    proba = float(pipe.predict_proba(sample_df)[:, 1][0])
    label = int(proba >= 0.5)
    assert label in (0, 1), "predicted label must be 0 or 1"
    assert 0.0 <= proba <= 1.0, "probability must be in [0, 1]"
    print(
        "[predict] sample customer -> churn=%d  probability=%.4f  (%s)"
        % (label, proba, "likely to churn" if label else "likely to stay")
    )

    print("-" * 64)
    print("SMOKE OK  (data source: %s)" % source)


if __name__ == "__main__":
    main()
