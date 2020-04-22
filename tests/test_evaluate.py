"""Tests for compute_metrics."""

import numpy as np

from src.evaluate import compute_metrics


def test_metrics_perfect():
    y = [0, 1, 0, 1]
    m = compute_metrics(y, y, y_proba=[0.1, 0.9, 0.2, 0.85])
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0


def test_metrics_handles_single_class_proba():
    y = [1, 1, 1, 1]
    m = compute_metrics(y, y, y_proba=[0.7, 0.8, 0.6, 0.55])
    # roc_auc undefined for single class - should be None, not crash
    assert m["roc_auc"] is None


def test_metrics_no_proba():
    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 1, 1]
    m = compute_metrics(y_true, y_pred)
    assert "roc_auc" not in m
    assert 0.0 <= m["accuracy"] <= 1.0
