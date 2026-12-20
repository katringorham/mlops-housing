"""
Run every experiment listed in configs/experiments.yaml, each as its own MLflow run.

Run:  python -m src.run_experiments
"""

import copy

import yaml

from src.evaluate import check_thresholds
from src.preprocess import load_config
from src.train import train


def main():
    base_config = load_config("configs/config.yaml")
    with open("configs/experiments.yaml") as f:
        experiments = yaml.safe_load(f)["experiments"]

    for experiment in experiments:
        config = copy.deepcopy(base_config)
        config["model"] = experiment["model"]
        print(f"Running {experiment['name']}...")
        metrics = train(config, run_name=experiment["name"])
        passed = not check_thresholds(metrics, config["thresholds"])
        print(
            f"  Cross-validation: RMSE ${metrics['rmse']:,.0f} | MAE ${metrics['mae']:,.0f} | "
            f"R2 {metrics['r2']:.3f} | {'passes' if passed else 'FAILS'} thresholds"
        )

    print("\nDone. Select the best run and test it with:  python -m src.compare_experiments")


if __name__ == "__main__":
    main()