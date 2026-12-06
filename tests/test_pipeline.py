"""Pipeline tests: end-to-end run, feature-family comparison, negative
controls, model save/load round trip, and CLI parity (proofs P1, P2, P3).
"""

import json
import subprocess
import sys

import numpy as np
import pytest

from brainbot import pipeline, synthetic


@pytest.fixture(scope="module")
def demo_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "demo.csv"
    synthetic.generate_demo_csv(str(path), seed=42)
    return str(path)


@pytest.fixture(scope="module")
def demo_df(demo_csv):
    return pipeline.load_csv(demo_csv)


def test_demo_csv_shape(demo_df):
    assert len(demo_df) == 120 * 200
    assert set(demo_df["label"].unique()) == {0, 1, 2}
    assert demo_df["target"].notna().all()


def test_pipeline_defaults_produce_strong_metrics(demo_df):
    """Same frame, same split: regression and classification both score."""
    result = pipeline.run_pipeline(demo_df)
    assert not result["stopped"]
    assert result["regression_metrics"]["r2"] > 0.8
    assert result["classification_metrics"]["accuracy"] > 0.8


def test_feature_family_runs_each_produce_metrics(demo_df):
    """Envelope-only, phase-only, and combined runs each report metrics."""
    for selected in ({"power"}, {"connectivity"}, None):
        result = pipeline.run_pipeline(demo_df, selected_features=selected)
        assert "mse" in result["regression_metrics"]
        assert "accuracy" in result["classification_metrics"]
        assert result["regression_metrics"]["r2"] > 0.0


def test_mlp_and_svm_models_run(demo_df):
    # Both alternate model families must run and report metrics. The MLP
    # regressor is genuinely weaker than linear regression on this small
    # synthetic set (R2 about 0.47): the comparison across models is the
    # point of the workbench, so the bar here is "runs and beats chance",
    # not "beats linear".
    for reg, clf in (("mlp", "mlp"), ("svm", "svm")):
        result = pipeline.run_pipeline(
            demo_df, regression_model=reg, classification_model=clf)
        assert result["regression_metrics"]["r2"] > 0.3
        assert result["classification_metrics"]["accuracy"] > 0.5


def test_negative_control_shuffled_labels_collapse(demo_df):
    """Shuffled labels must collapse accuracy to near chance and R2 near 0."""
    result = pipeline.run_pipeline(demo_df, shuffle_labels=True)
    assert result["classification_metrics"]["accuracy"] < 0.55
    assert result["regression_metrics"]["r2"] < 0.3


def test_negative_control_permuted_features_collapse(demo_df):
    result = pipeline.run_pipeline(demo_df, permute_features=True)
    assert result["classification_metrics"]["accuracy"] < 0.6
    assert result["regression_metrics"]["r2"] < 0.3


def test_model_save_load_round_trip_identical(demo_df, tmp_path):
    result = pipeline.run_pipeline(demo_df)
    path = str(tmp_path / "models.pkl")
    pipeline.save_models(path, result)
    loaded = pipeline.load_models(path)
    from sklearn.model_selection import train_test_split
    _a, x_test, _b, _c, _d, _e = train_test_split(
        result["features"].to_numpy(dtype=float),
        result["labels"], result["targets"],
        test_size=0.25, random_state=42, stratify=result["labels"])
    assert pipeline.predictions_match(result, loaded, x_test)


def test_cli_parity_with_pipeline(demo_csv, demo_df):
    """CLI on the same CSV and seed must produce identical metrics."""
    out = subprocess.run(
        [sys.executable, "-m", "brainbot.cli", "--csv", demo_csv, "--json"],
        capture_output=True, text=True, check=True)
    cli = json.loads(out.stdout)
    direct = pipeline.run_pipeline(demo_df)
    assert cli["regression_metrics"]["mse"] == pytest.approx(
        direct["regression_metrics"]["mse"])
    assert cli["regression_metrics"]["r2"] == pytest.approx(
        direct["regression_metrics"]["r2"])
    assert cli["classification_metrics"]["accuracy"] == pytest.approx(
        direct["classification_metrics"]["accuracy"])
    assert cli["classification_metrics"]["f1"] == pytest.approx(
        direct["classification_metrics"]["f1"])


def test_stop_flag_halts_before_run(demo_df):
    flag = pipeline.StopFlag()
    flag.request_stop()
    result = pipeline.run_pipeline(demo_df, stop_flag=flag)
    assert result["stopped"] is True
