"""Model evaluation: compute metrics and check them against minimum thresholds."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred):
    """
    rmse: typical error in dollars, punishing big misses more (primary metric, lower is better)
    mae:  average error in dollars (lower is better)
    r2:   share of the variation in house prices the model explains (1.0 = perfect)
    """
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def check_thresholds(metrics, thresholds):
    """Return a list of failure messages. An empty list means the model passed."""
    failures = []
    if metrics["r2"] < thresholds["min_r2"]:
        failures.append(f"R2 {metrics['r2']:.3f} is below the minimum {thresholds['min_r2']}")
    if metrics["rmse"] > thresholds["max_rmse"]:
        failures.append(
            f"RMSE ${metrics['rmse']:,.0f} is above the maximum ${thresholds['max_rmse']:,}"
        )
    return failures
