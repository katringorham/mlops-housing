"""Model evaluation: compute metrics and check them against minimum thresholds."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate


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


def cross_validate_model(model, X, y, folds=5, random_state=42):
    """
    Score a model with k-fold cross-validation on the given (training) rows:
    split them into `folds` parts, train on all but one part and score on the part
    left out, once per part, then average. Every row is scored exactly once by a
    model that didn't see it, and the test rows are never involved.

    Returns the same keys as compute_metrics, plus rmse_std (how much RMSE varied
    between folds, a sign of how stable the score is).
    """
    cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=-1,  # use all CPU cores, one fold per core
    )
    # scikit-learn reports errors as negative numbers (higher = better); flip them back.
    rmse_per_fold = -scores["test_rmse"]
    return {
        "rmse": float(rmse_per_fold.mean()),
        "mae": float(-scores["test_mae"].mean()),
        "r2": float(scores["test_r2"].mean()),
        "rmse_std": float(rmse_per_fold.std()),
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