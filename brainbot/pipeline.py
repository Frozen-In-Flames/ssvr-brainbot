"""Pipeline for SSVR BrainBot: load CSV, extract features, train and test.

Regression and classification train on the same feature frame and the
same train/test split (stratified on the label), so one dataset yields
both a continuous value and a discrete state in a single run. The
pipeline is shared by the CLI and the tkinter GUI.

A cooperative stop flag replaces the printed article code's thread
terminate call: Python threads cannot be terminated from outside, so
the worker checks the flag between stages and stops cleanly.
"""

import pickle
import threading

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import features as feat
from . import metrics
from . import models


class StopFlag:
    """Cooperative stop flag. Set from the GUI Stop menu or a signal."""

    def __init__(self):
        self._event = threading.Event()

    def request_stop(self):
        self._event.set()

    def is_set(self):
        return self._event.is_set()

    def clear(self):
        self._event.clear()


def detect_columns(df):
    """Split CSV columns into EEG channels, behavioral columns, and targets.

    EEG channels are columns named ch1, ch2, ... (case-insensitive).
    Behavioral columns are the article's eye opening, verbal response,
    and motor response columns. "label" is the discrete state and
    "target" is the numeric value. "epoch" and "time" are structural.
    """
    cols = list(df.columns)
    lower = {c.lower(): c for c in cols}
    eeg = [lower[k] for k in sorted(lower) if k.startswith("ch") and k[2:].isdigit()]
    behavioral = []
    for name in ("eye_opening", "verbal_response", "motor_response"):
        if name in lower:
            behavioral.append(lower[name])
    return {
        "eeg": eeg,
        "behavioral": behavioral,
        "epoch": lower.get("epoch", "epoch"),
        "label": lower.get("label", "label"),
        "target": lower.get("target", "target"),
    }


def load_csv(path):
    """Load a CSV file into a DataFrame."""
    return pd.read_csv(path)


def run_pipeline(df, fs=100.0, selected_features=None,
                 regression_model="linear", classification_model="logistic",
                 seed=42, test_size=0.25, stop_flag=None,
                 shuffle_labels=False, permute_features=False):
    """Run the full pipeline on a loaded DataFrame.

    Returns a result dict with the feature frame, the trained models,
    predictions, and both metric sets. shuffle_labels and
    permute_features are negative controls: with shuffled labels the
    classification accuracy must collapse to near chance and the
    regression R-squared to near zero.
    """
    if stop_flag is not None and stop_flag.is_set():
        return {"stopped": True}
    columns = detect_columns(df)
    frame, labels, targets = feat.extract_features(
        df,
        eeg_cols=columns["eeg"],
        behavioral_cols=columns["behavioral"],
        epoch_col=columns["epoch"],
        label_col=columns["label"],
        target_col=columns["target"],
        fs=fs,
        selected=selected_features,
    )
    if stop_flag is not None and stop_flag.is_set():
        return {"stopped": True, "features": frame}
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        labels = rng.permutation(labels)
        targets = rng.permutation(targets)
    if permute_features:
        rng = np.random.default_rng(seed)
        frame = frame.copy()
        for col in frame.columns:
            frame[col] = rng.permutation(frame[col].to_numpy())
    x_train, x_test, y_lab_train, y_lab_test, y_tar_train, y_tar_test = train_test_split(
        frame.to_numpy(dtype=float), labels, targets,
        test_size=test_size, random_state=seed, stratify=labels,
    )
    reg = models.make_regression_model(regression_model, seed)
    clf = models.make_classification_model(classification_model, seed)
    reg.fit(x_train, y_tar_train)
    if stop_flag is not None and stop_flag.is_set():
        return {"stopped": True, "features": frame}
    clf.fit(x_train, y_lab_train)
    reg_pred = reg.predict(x_test)
    clf_pred = clf.predict(x_test)
    return {
        "stopped": False,
        "features": frame,
        "feature_names": list(frame.columns),
        "labels": labels,
        "targets": targets,
        "regression_model": reg,
        "classification_model": clf,
        "regression_model_name": regression_model,
        "classification_model_name": classification_model,
        "seed": seed,
        "test_size": test_size,
        "regression_metrics": metrics.regression_metrics(y_tar_test, reg_pred),
        "classification_metrics": metrics.classification_metrics(y_lab_test, clf_pred),
        "regression_predictions": reg_pred,
        "classification_predictions": clf_pred,
        "y_target_test": y_tar_test,
        "y_label_test": y_lab_test,
    }


def save_models(path, result):
    """Save trained models, feature names, and the run seed with pickle.

    Local files only. Never load a model file from an untrusted source:
    pickle can execute arbitrary code on load.
    """
    payload = {
        "regression_model": result["regression_model"],
        "classification_model": result["classification_model"],
        "regression_model_name": result["regression_model_name"],
        "classification_model_name": result["classification_model_name"],
        "feature_names": result["feature_names"],
        "seed": result["seed"],
    }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def load_models(path):
    """Load models saved by save_models. Local files only."""
    with open(path, "rb") as handle:
        return pickle.load(handle)


def predictions_match(result, loaded, x_test):
    """Round-trip check: predictions identical before and after reload."""
    reg_before = result["regression_model"].predict(x_test)
    clf_before = result["classification_model"].predict(x_test)
    reg_after = loaded["regression_model"].predict(x_test)
    clf_after = loaded["classification_model"].predict(x_test)
    return bool(
        np.allclose(reg_before, reg_after)
        and np.array_equal(clf_before, clf_after)
    )
