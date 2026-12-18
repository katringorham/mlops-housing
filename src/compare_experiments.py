"""
Query all MLflow runs and pick the best one by RMSE (the primary metric).

Run:  python -m src.compare_experiments
"""

import mlflow
import pandas as pd

from src.preprocess import load_config


def main():
    config = load_config()
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])

    runs = mlflow.search_runs(
        experiment_names=[config["mlflow"]["experiment_name"]],
        order_by=["metrics.rmse ASC"],  # lowest error first
    )
    if runs.empty:
        print("No runs found. Run python -m src.run_experiments first.")
        return

    table = runs[
        [
            "tags.mlflow.runName",
            "params.model_type",
            "metrics.rmse",
            "metrics.mae",
            "metrics.r2",
            "params.data_version",
        ]
    ]
    table.columns = ["run_name", "model_type", "rmse", "mae", "r2", "data_version"]

    pd.set_option("display.width", 120)
    print(f"All runs ({len(table)}), best first:\n")
    print(table.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    best = runs.iloc[0]
    print("\nBest run:")
    print(f"  Name:   {best['tags.mlflow.runName']}")
    print(f"  Run ID: {best['run_id']}")
    print(f"  RMSE:   ${best['metrics.rmse']:,.0f}")
    print(f"  R2:     {best['metrics.r2']:.3f}")
    print(f"  Load it with: mlflow.sklearn.load_model('runs:/{best['run_id']}/model')")


if __name__ == "__main__":
    main()
