"""
Train a house-price model using the settings in configs/config.yaml,
log everything to MLflow, and fail if the model misses the minimum scores.

Run:  python -m src.train
"""

import argparse
import hashlib
import sys

import mlflow
import mlflow.sklearn
import yaml
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.evaluate import check_thresholds, compute_metrics
from src.preprocess import build_preprocessor, load_config, load_data, split_train_test

MODELS = {
    "linear_regression": LinearRegression,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


def build_model(model_type, params=None):
    """Preprocessing + regressor chained together, so both are fitted and saved as one model."""
    if model_type not in MODELS:
        raise ValueError(f"Unknown model type '{model_type}'. Choose from {list(MODELS)}")
    regressor = MODELS[model_type](**(params or {}))
    return Pipeline([("preprocess", build_preprocessor()), ("model", regressor)])


def get_data_version(dvc_file, data_path):
    """
    The data version is the fingerprint (md5 hash) DVC recorded in the .dvc pointer file.
    We also fingerprint the file actually loaded, to confirm it is that same version.
    """
    try:
        with open(dvc_file) as f:
            dvc_md5 = yaml.safe_load(f)["outs"][0]["md5"]
    except FileNotFoundError:
        dvc_md5 = "unknown"
    with open(data_path, "rb") as f:
        file_md5 = hashlib.md5(f.read()).hexdigest()
    return dvc_md5, file_md5


def train(config, run_name=None):
    """Train one model, log it to MLflow, and return its metrics."""
    data_cfg, model_cfg = config["data"], config["model"]

    df = load_data(data_cfg["path"], data_cfg.get("source_url"))
    X_train, X_test, y_train, y_test = split_train_test(
        df, test_size=data_cfg["test_size"], random_state=data_cfg["random_state"]
    )
    dvc_md5, file_md5 = get_data_version(data_cfg["dvc_file"], data_cfg["path"])

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=run_name or model_cfg["type"]):
        # 1. Settings that went in
        mlflow.log_param("model_type", model_cfg["type"])
        mlflow.log_params(model_cfg.get("params") or {})
        mlflow.log_param("test_size", data_cfg["test_size"])
        mlflow.log_param("split_random_state", data_cfg["random_state"])

        # 2. Which data was used
        mlflow.log_param("data_version", dvc_md5)
        mlflow.set_tag("data_file_md5", file_md5)
        mlflow.set_tag("data_matches_dvc", str(dvc_md5 == file_md5))
        mlflow.log_param("n_train_rows", len(X_train))

        # 3. Train and score on the test rows the model never saw
        model = build_model(model_cfg["type"], model_cfg.get("params"))
        model.fit(X_train, y_train)
        metrics = compute_metrics(y_test, model.predict(X_test))
        mlflow.log_metrics(metrics)

        # 4. Save the fitted model (preprocessing included) as an MLflow artifact
        # (cloudpickle = the classic format; newer MLflow defaults to a stricter
        # format that refuses tree models unless you list them as trusted.)
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_test.head(3),
            serialization_format="cloudpickle",
        )

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = train(config)

    print(f"Model: {config['model']['type']}")
    print(f"  RMSE: ${metrics['rmse']:,.0f}")
    print(f"  MAE:  ${metrics['mae']:,.0f}")
    print(f"  R2:   {metrics['r2']:.3f}")

    failures = check_thresholds(metrics, config["thresholds"])
    if failures:
        print("\nFAILED minimum performance checks:")
        for message in failures:
            print(f"  - {message}")
        sys.exit(1)
    print("\nPassed minimum performance checks.")


if __name__ == "__main__":
    main()
