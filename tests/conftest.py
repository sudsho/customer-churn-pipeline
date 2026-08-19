"""shared fixtures."""

import pandas as pd
import pytest


@pytest.fixture
def sample_record():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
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
        "TotalCharges": 1145.30,
    }


@pytest.fixture
def small_df(sample_record):
    contracts = ["Month-to-month", "One year", "Two year"]
    payments = ["Electronic check", "Mailed check", "Bank transfer (automatic)"]
    rows = []
    for i in range(20):
        r = dict(sample_record)
        r["customerID"] = "id-%d" % i
        r["tenure"] = i + 1
        # vary a couple of categoricals so one-hot actually expands columns
        r["Contract"] = contracts[i % len(contracts)]
        r["PaymentMethod"] = payments[i % len(payments)]
        r["Churn"] = "Yes" if i % 3 == 0 else "No"
        rows.append(r)
    return pd.DataFrame(rows)
