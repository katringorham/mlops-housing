"""Model validation tests: train on a small sample and check the predictions."""

import numpy as np
import pytest

from src.evaluate import check_thresholds, compute_metrics, cross_validate_model
from src.preprocess import load_config, load_data, split_train_test
from src.train import build_model


@pytest.fixture(scope="module")
def small_split():
    """3,000 random rows, split 80/20, so the tests run in seconds."""
    config = load_config()
    df = load_data(config["data"]["path"], config["data"]["source_url"])
    sample = df.sample(n=3000, random_state=0)
    return split_train_test(sample, test_size=0.2, random_state=0)


@pytest.fixture(scope="module")
def fitted_forest(small_split):
    X_train, _, y_train, _ = small_split
    model = build_model("random_forest", {"n_estimators": 30, "random_state": 0})
    return model.fit(X_train, y_train)


def test_predictions_have_correct_type_and_shape(fitted_forest, small_split):
    _, X_test, _, _ = small_split
    predictions = fitted_forest.predict(X_test)
    assert isinstance(predictions, np.ndarray)
    assert predictions.shape == (len(X_test),)  # one number per house
    assert np.issubdtype(predictions.dtype, np.floating)
    assert not np.isnan(predictions).any()


def test_model_beats_minimum_performance(fitted_forest, small_split):
    _, X_test, _, y_test = small_split
    metrics = compute_metrics(y_test, fitted_forest.predict(X_test))
    assert metrics["r2"] > 0.6
    assert metrics["rmse"] < 75_000


def test_model_beats_guessing_the_average(fitted_forest, small_split):
    _, X_test, y_train, y_test = small_split
    model_rmse = compute_metrics(y_test, fitted_forest.predict(X_test))["rmse"]
    guess_rmse = compute_metrics(y_test, np.full(len(y_test), y_train.mean()))["rmse"]
    assert model_rmse < guess_rmse * 0.6


def test_cross_validation_uses_only_the_rows_given(small_split):
    X_train, _, y_train, _ = small_split
    model = build_model("linear_regression")
    metrics = cross_validate_model(model, X_train, y_train, folds=3, random_state=0)
    assert set(metrics) == {"rmse", "mae", "r2", "rmse_std"}
    assert metrics["rmse"] > 0 and metrics["rmse_std"] >= 0
    assert 0 < metrics["r2"] < 1
    # Cross-validation fits copies of the model, so the original stays unfitted:
    # nothing about the held-out rows can leak into it this way.
    assert not hasattr(model.named_steps["model"], "coef_")


def test_unknown_model_type_raises_error():
    with pytest.raises(ValueError, match="Unknown model type"):
        build_model("magic_model")


def test_check_thresholds_flags_weak_model():
    thresholds = {"min_r2": 0.7, "max_rmse": 65000}
    assert check_thresholds({"r2": 0.8, "rmse": 50000}, thresholds) == []
    assert len(check_thresholds({"r2": 0.5, "rmse": 90000}, thresholds)) == 2