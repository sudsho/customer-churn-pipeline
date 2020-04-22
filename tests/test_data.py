"""Tests for src.data."""

import os

import pytest

from src.data import load_csv


def test_load_csv_missing_path():
    with pytest.raises(FileNotFoundError):
        load_csv("does/not/exist.csv")


def test_load_csv_required_cols(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("col1,col2\n1,2\n")
    with pytest.raises(ValueError):
        load_csv(str(bad))


def test_load_csv_real_file():
    # the repo ships the canonical dataset; sanity check
    path = "data/Telco-Customer-Churn.csv"
    if not os.path.exists(path):
        pytest.skip("dataset not present in this checkout")
    df = load_csv(path)
    assert "Churn" in df.columns
    assert len(df) > 100
