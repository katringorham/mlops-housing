"""
Compare all MLflow runs, select the best one by cross-validation RMSE, and only
then score that one model on the held-out test set.

1. Rank:    every run by its cross-validation RMSE (training rows only).
2. Select:  the run with the lowest cross-validation RMSE.
3. Test:    load the selected model and score it ONCE on the test rows. This is the
            final, reported result. The test scores are logged to that run and it
            is tagged final_model=true.

Run:  python -m src.compare_experiments
"""

import sys

import mlflow
import mlflow.sklearn
import pandas as pd

from src.evaluate import check_thresholds, compute_metrics
from src.preprocess import load_config, load_data, split_train_test


def rank_runs(config):
    """Return all runs that have cross-validation scores, best (lowest CV RMSE) first."""
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    return mlflow.search_runs(
        experiment_names=[config["mlflow"]["experiment_name"]],
        filter_string="metrics.cv_rmse > 0",
        order_by=["metrics.cv_rmse ASC"],
    )


def evaluate_on_test(config, run_id):
    """Score one run's model on the held-out test rows and log the result to that run."""
    data_cfg = config["data"]
    df = load_data(data_cfg["path"], data_cfg.get("source_url"))
    _, X_test, _, y_test = split_train_test(
        df, test_size=data_cfg["test_size"], random_state=data_cfg["random_state"]
    )
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    metrics = compute_metrics(y_test, model.predict(X_test))

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{name}": value for name, value in metrics.items()})
        mlflow.set_tag("final_model", "true")
    return metrics, len(X_test)


def main():
    config = load_config()
    runs = rank_runs(config)
    if runs.empty:
        print("No runs with cross-validation scores. Run python -m src.run_experiments first.")
        sys.exit(1)

    # 1. Rank (cross-validation scores only; the test set plays no part)
    table = runs[
        [
            "tags.mlflow.runName",
            "params.model_type",
            "metrics.cv_rmse",
            "metrics.cv_rmse_std",
            "metrics.cv_mae",
            "metrics.cv_r2",
        ]
    ]
    table.columns = ["run_name", "model_type", "cv_rmse", "cv_rmse_std", "cv_mae", "cv_r2"]
    pd.set_option("display.width", 120)
    print(f"All runs ({len(table)}), ranked by cross-validation RMSE on the training rows:\n")
    print(table.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    # 2. Select
    best = runs.iloc[0]
    print(f"\nSelected: {best['tags.mlflow.runName']} (run ID {best['run_id']})")
    print(f"  Cross-validation RMSE: ${best['metrics.cv_rmse']:,.0f}")

    # 3. Test the selected model once
    metrics, n_test = evaluate_on_test(config, best["run_id"])
    print(f"\nFinal result on the held-out test set ({n_test:,} rows, used only here):")
    print(f"  RMSE: ${metrics['rmse']:,.0f}")
    print(f"  MAE:  ${metrics['mae']:,.0f}")
    print(f"  R2:   {metrics['r2']:.3f}")
    print(f"  Load it with: mlflow.sklearn.load_model('runs:/{best['run_id']}/model')")

    failures = check_thresholds(metrics, config["thresholds"])
    if failures:
        print("\nFAILED minimum performance checks on the test set:")
        for message in failures:
            print(f"  - {message}")
        sys.exit(1)
    print("\nPassed minimum performance checks on the test set.")


if __name__ == "__main__":
    main()