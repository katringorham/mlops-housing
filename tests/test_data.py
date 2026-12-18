"""Data validation tests: check the real dataset looks the way the code expects."""

import pandas as pd
import pytest

from src.preprocess import REQUIRED_COLUMNS, load_config, load_data


@pytest.fixture(scope="module")
def housing():
    config = load_config()
    return load_data(config["data"]["path"], config["data"]["source_url"])


def test_expected_columns_present(housing):
    missing = [col for col in REQUIRED_COLUMNS if col not in housing.columns]
    assert missing == []


def test_enough_rows(housing):
    assert len(housing) >= 1000


def test_target_within_reasonable_range(housing):
    # House values in this dataset are capped at $500,001; none are negative or blank.
    target = housing["median_house_value"]
    assert target.notna().all()
    assert target.between(10_000, 500_001).all()


def test_coordinates_inside_california(housing):
    assert housing["latitude"].between(32, 42.1).all()
    assert housing["longitude"].between(-124.5, -114).all()


def test_numeric_features_within_expected_ranges(housing):
    assert housing["housing_median_age"].between(1, 52).all()
    assert housing["median_income"].between(0, 20).all()  # in tens of thousands of dollars
    for col in ["total_rooms", "population", "households"]:
        assert (housing[col] > 0).all(), f"{col} has zero or negative values"


def test_ocean_proximity_has_only_known_categories(housing):
    known = {"<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"}
    assert set(housing["ocean_proximity"].dropna().unique()) <= known


def test_missing_values_only_where_expected(housing):
    # Only total_bedrooms has gaps, and only a small share of rows.
    columns_with_gaps = housing.columns[housing.isna().any()].tolist()
    assert columns_with_gaps == ["total_bedrooms"]
    assert housing["total_bedrooms"].isna().mean() < 0.05
