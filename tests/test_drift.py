"""Tests for the drift monitoring helpers."""

import pandas as pd
import pytest

from src.monitor_drift import is_drifted, run_drift_check, simulate_drift
from src.preprocess import load_config, load_data, split_features_target


@pytest.fixture(scope="module")
def features():
    config = load_config()
    df = load_data(config["data"]["path"], config["data"]["source_url"])
    X, _ = split_features_target(df.sample(n=3000, random_state=0))
    return X


def test_is_drifted_reads_p_values_and_distances_correctly():
    # p-value tests: a SMALL value means drift
    assert is_drifted(0.01, "K-S p_value", 0.05)
    assert not is_drifted(0.40, "K-S p_value", 0.05)
    # distance tests: a LARGE value means drift
    assert is_drifted(0.30, "Wasserstein distance (normed)", 0.1)
    assert not is_drifted(0.02, "Wasserstein distance (normed)", 0.1)


def test_simulate_drift_does_not_modify_original(features):
    original = features.copy()
    simulate_drift(features)
    pd.testing.assert_frame_equal(features, original)


def test_no_drift_when_comparing_data_with_itself(features):
    _, summary = run_drift_check(features, features)
    assert summary["drifted_features"] == 0


def test_simulated_drift_is_detected(features):
    reference = features.iloc[:1500]
    current = simulate_drift(features.iloc[1500:])
    _, summary = run_drift_check(reference, current)
    assert summary["features"]["median_income"]["drifted"]
    assert summary["drift_share"] > 0.3
