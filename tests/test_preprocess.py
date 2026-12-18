"""Unit tests for the preprocessing functions, using a tiny hand-made table."""

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    build_preprocessor,
    split_features_target,
    validate_input,
)


@pytest.fixture
def sample_df():
    """Five made-up districts, with one gap in a numeric and one in a categorical column."""
    return pd.DataFrame(
        {
            "longitude": [-122.2, -118.3, -121.9, -117.1, -119.8],
            "latitude": [37.9, 34.1, 37.4, 32.7, 36.7],
            "housing_median_age": [41.0, 21.0, 30.0, 15.0, 52.0],
            "total_rooms": [880.0, 7099.0, 1467.0, 2500.0, 919.0],
            "total_bedrooms": [129.0, np.nan, 190.0, 400.0, 213.0],
            "population": [322.0, 2401.0, 496.0, 1200.0, 413.0],
            "households": [126.0, 1138.0, 177.0, 380.0, 193.0],
            "median_income": [8.3, 8.1, 7.3, 3.5, 2.1],
            "ocean_proximity": ["NEAR BAY", "<1H OCEAN", np.nan, "NEAR OCEAN", "INLAND"],
            "median_house_value": [452600.0, 358500.0, 352100.0, 180000.0, 72000.0],
        }
    )


# --- Missing values -------------------------------------------------------


def test_preprocessor_fills_missing_values(sample_df):
    X, _ = split_features_target(sample_df)
    output = build_preprocessor().fit_transform(X)
    assert not np.isnan(output).any()


def test_missing_numeric_value_filled_with_median(sample_df):
    X, _ = split_features_target(sample_df)
    preprocessor = build_preprocessor().fit(X)
    imputer = preprocessor.named_transformers_["numeric"].named_steps["impute"]
    bedrooms_position = list(X.columns).index("total_bedrooms")
    # Median of the four known values 129, 190, 213, 400 is 201.5
    assert imputer.statistics_[bedrooms_position] == pytest.approx(201.5)


# --- Categorical encoding -------------------------------------------------


def test_categorical_column_is_one_hot_encoded(sample_df):
    X, _ = split_features_target(sample_df)
    output = build_preprocessor().fit_transform(X)
    # 8 numeric columns + 4 categories seen in the sample (one row was blank)
    assert output.shape == (5, 8 + 4)
    one_hot_part = output[:, 8:]
    assert set(np.unique(one_hot_part)) <= {0.0, 1.0}
    # Every row belongs to exactly one category
    assert (one_hot_part.sum(axis=1) == 1).all()


def test_unseen_category_does_not_crash(sample_df):
    X, _ = split_features_target(sample_df)
    preprocessor = build_preprocessor().fit(X)
    new_row = X.iloc[[0]].copy()
    new_row["ocean_proximity"] = "ISLAND"  # never seen during fitting
    output = preprocessor.transform(new_row)
    assert output[:, 8:].sum() == 0  # encoded as all zeros instead of an error


# --- Original data is left alone ------------------------------------------


def test_split_does_not_modify_original(sample_df):
    original = sample_df.copy()
    split_features_target(sample_df)
    pd.testing.assert_frame_equal(sample_df, original)


def test_preprocessor_does_not_modify_original(sample_df):
    X, _ = split_features_target(sample_df)
    original = X.copy()
    build_preprocessor().fit_transform(X)
    pd.testing.assert_frame_equal(X, original)  # the gaps are still there


# --- Invalid input raises clear errors ------------------------------------


def test_validate_rejects_non_dataframe():
    with pytest.raises(TypeError):
        validate_input([1, 2, 3])


def test_validate_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="empty"):
        validate_input(pd.DataFrame())


def test_validate_rejects_missing_columns(sample_df):
    with pytest.raises(ValueError, match="median_income"):
        validate_input(sample_df.drop(columns=["median_income"]))
