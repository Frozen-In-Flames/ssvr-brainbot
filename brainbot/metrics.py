"""Pure metric functions for SSVR BrainBot.

Implemented directly from their definitions so the metric code itself is
verified by unit tests on a fixed tiny dataset with hand-checked expected
values (see tests/test_metrics.py). These are the metrics the article
names: mean squared error and R-squared for regression; accuracy,
precision, recall, and F1-score for classification.
"""

import numpy as np


def mean_squared_error(y_true, y_pred):
    """Mean of squared errors."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


def r_squared(y_true, y_pred):
    """R-squared: 1 minus residual sum of squares over total sum of squares."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def accuracy(y_true, y_pred):
    """Fraction of correct predictions."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def _per_class_counts(y_true, y_pred, labels):
    counts = {}
    for label in labels:
        tp = int(np.sum((y_true == label) & (y_pred == label)))
        fp = int(np.sum((y_true != label) & (y_pred == label)))
        fn = int(np.sum((y_true == label) & (y_pred != label)))
        counts[label] = (tp, fp, fn)
    return counts


def precision(y_true, y_pred, average="macro"):
    """Macro-averaged precision across classes (default) or per class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = sorted(set(y_true) | set(y_pred))
    counts = _per_class_counts(y_true, y_pred, labels)
    per = {}
    for label, (tp, fp, _fn) in counts.items():
        per[label] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    if average == "macro":
        return float(np.mean(list(per.values())))
    return per


def recall(y_true, y_pred, average="macro"):
    """Macro-averaged recall across classes (default) or per class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = sorted(set(y_true) | set(y_pred))
    counts = _per_class_counts(y_true, y_pred, labels)
    per = {}
    for label, (tp, _fp, fn) in counts.items():
        per[label] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if average == "macro":
        return float(np.mean(list(per.values())))
    return per


def f1_score(y_true, y_pred, average="macro"):
    """Macro-averaged F1 across classes (default) or per class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = sorted(set(y_true) | set(y_pred))
    prec = precision(y_true, y_pred, average=None)
    rec = recall(y_true, y_pred, average=None)
    per = {}
    for label in labels:
        p, r = prec[label], rec[label]
        per[label] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    if average == "macro":
        return float(np.mean(list(per.values())))
    return per


def regression_metrics(y_true, y_pred):
    """Both regression metrics as a dict."""
    return {
        "mse": mean_squared_error(y_true, y_pred),
        "r2": r_squared(y_true, y_pred),
    }


def classification_metrics(y_true, y_pred):
    """All four classification metrics as a dict."""
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
