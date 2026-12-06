"""Metric unit tests (proof P4): fixed tiny dataset, hand-checked values.

Hand-checked by direct calculation:
- y_true = [3, -0.5, 2, 7], y_pred = [2.5, 0, 2, 8]
  errors: 0.5, -0.5, 0, -1; squared: 0.25, 0.25, 0, 1; sum 1.5
  MSE = 1.5 / 4 = 0.375
  mean(y_true) = 2.875; SS_tot = 0.015625 + 11.390625 + 0.765625 + 17.015625
  = 29.1875; R2 = 1 - 1.5 / 29.1875 = 0.948608...
- y_true = [0, 0, 1, 1, 2, 2], y_pred = [0, 1, 1, 1, 2, 0]
  accuracy = 4 / 6 = 0.666667
  precision per class: 0.5, 0.666667, 1.0; macro = 0.722222
  recall per class: 0.5, 1.0, 0.5; macro = 0.666667
  F1 per class: 0.5, 0.8, 0.666667; macro = 0.655556
"""

import pytest

from brainbot import metrics


def test_mse_hand_checked():
    assert metrics.mean_squared_error([3, -0.5, 2, 7], [2.5, 0, 2, 8]) == pytest.approx(0.375)


def test_r_squared_hand_checked():
    assert metrics.r_squared([3, -0.5, 2, 7], [2.5, 0, 2, 8]) == pytest.approx(0.948608137, abs=1e-6)


def test_r_squared_perfect_is_one():
    assert metrics.r_squared([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_accuracy_hand_checked():
    assert metrics.accuracy([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0]) == pytest.approx(2 / 3)


def test_precision_hand_checked():
    assert metrics.precision([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0]) == pytest.approx(0.722222, abs=1e-6)


def test_recall_hand_checked():
    assert metrics.recall([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0]) == pytest.approx(2 / 3)


def test_f1_hand_checked():
    assert metrics.f1_score([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0]) == pytest.approx(0.655556, abs=1e-6)


def test_perfect_classification_is_one():
    y = [0, 1, 2, 0, 1, 2]
    assert metrics.accuracy(y, y) == pytest.approx(1.0)
    assert metrics.precision(y, y) == pytest.approx(1.0)
    assert metrics.recall(y, y) == pytest.approx(1.0)
    assert metrics.f1_score(y, y) == pytest.approx(1.0)
