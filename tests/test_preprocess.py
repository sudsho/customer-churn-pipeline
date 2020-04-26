"""Tests for the preprocessing module."""

import pandas as pd

from src.preprocess import build_preprocessor, clean, encode_target, split_xy


def test_clean_drops_customer_id(small_df):
    out = clean(small_df)
    assert "customerID" not in out.columns


def test_encode_target_yes_no():
    s = pd.Series(["Yes", "No", "yes", " no "])
    out = encode_target(s)
    assert list(out) == [1, 0, 1, 0]


def test_split_xy_separates_target(small_df):
    X, y = split_xy(small_df)
    assert "Churn" not in X.columns
    assert len(X) == len(y)


def test_preprocessor_fits(small_df):
    df2 = clean(small_df)
    X, _ = split_xy(df2)
    pre = build_preprocessor()
    Xt = pre.fit_transform(X)
    assert Xt.shape[0] == X.shape[0]
    assert Xt.shape[1] > X.shape[1]  # one-hot expands cols


def test_preprocessor_handles_unseen_category(small_df):
    """Categories that appear at predict time but not training must not crash."""
    df2 = clean(small_df)
    X, _ = split_xy(df2)
    pre = build_preprocessor()
    pre.fit(X)
    novel = X.iloc[[0]].copy()
    novel.loc[:, "PaymentMethod"] = "Bitcoin"  # never seen
    out = pre.transform(novel)
    assert out.shape[0] == 1


def test_clean_handles_blank_total_charges():
    df = pd.DataFrame({
        "customerID": ["a", "b", "c"],
        "TotalCharges": [" ", "100.5", ""],
        "SeniorCitizen": ["1", "0", "1"],
    })
    out = clean(df)
    assert out["TotalCharges"].isna().sum() == 0
    assert out["SeniorCitizen"].dtype == int
