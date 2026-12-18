"""Data loading and preprocessing for the California housing dataset."""

import os
import urllib.request

import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
CATEGORICAL_FEATURES = ["ocean_proximity"]
TARGET = "median_house_value"
REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]


def load_config(path="configs/config.yaml"):
    """Read the YAML config file into a dictionary."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_data(path, source_url=None):
    """Load the dataset. If the file is missing and a URL is given, download it first."""
    if not os.path.exists(path):
        if source_url is None:
            raise FileNotFoundError(
                f"{path} not found. Run 'dvc pull' or 'python src/get_data.py'."
            )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(source_url, path)
    return pd.read_csv(path)


def validate_input(df, required_columns=REQUIRED_COLUMNS):
    """Raise an error if df isn't a non-empty DataFrame with the expected columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")
    if df.empty:
        raise ValueError("DataFrame is empty")
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def split_features_target(df, target=TARGET):
    """Return (X, y) without changing the original DataFrame."""
    validate_input(df)
    X = df.drop(columns=[target])
    y = df[target].copy()
    return X, y


def split_train_test(df, test_size=0.2, random_state=42):
    """Split into training and test rows. The same seed always gives the same split."""
    X, y = split_features_target(df)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_preprocessor():
    """
    Build the preprocessing steps. They learn their values (medians, categories,
    means) from the training rows only, when the model is fitted.

    Numeric columns:     fill gaps with the median, then scale to mean 0 / std 1.
    Categorical columns: fill gaps with the most common value, then one-hot encode.
    """
    numeric_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_steps = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_steps, NUMERIC_FEATURES),
            ("categorical", categorical_steps, CATEGORICAL_FEATURES),
        ]
    )
