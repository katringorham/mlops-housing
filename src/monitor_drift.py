"""
Drift monitoring: compare the training data (reference) with simulated
"production" data that arrives after the model is deployed.

Reference:  the training rows (the exact 80% split the model learned from).
Production: the held-out 20% of rows, with simulated changes applied to mimic
            house data collected a couple of years later (see simulate_drift).

Run:  python -m src.monitor_drift            (with simulated drift)
      python -m src.monitor_drift --no-drift (unchanged held-out rows, as a control)

Exits with code 1 if the share of drifted features is above
monitoring.drift_share_threshold in configs/config.yaml.
"""

import argparse
import json
import os
import sys

import numpy as np
from evidently import Report
from evidently.presets import DataDriftPreset

from src.preprocess import load_config, load_data, split_train_test


def simulate_drift(df, random_state=42):
    """
    Mimic plausible changes in the housing market a couple of years after training.
    Works on a copy; the original rows are not changed.
    """
    rng = np.random.default_rng(random_state)
    drifted = df.copy()

    # 1. Incomes rise with inflation and wage growth: about +25%, varying by district.
    drifted["median_income"] = drifted["median_income"] * rng.normal(1.25, 0.05, len(drifted))

    # 2. Every building is older, and little new housing was built: +5 years (data caps at 52).
    drifted["housing_median_age"] = (drifted["housing_median_age"] + 5).clip(upper=52)

    # 3. High coastal prices push people inland: 20% of coastal districts are now INLAND.
    coastal = drifted.index[drifted["ocean_proximity"] != "INLAND"]
    moved = rng.choice(coastal, size=int(len(coastal) * 0.2), replace=False)
    drifted.loc[moved, "ocean_proximity"] = "INLAND"

    # 4. Population grows about 10%; households, rooms and bedrooms stay roughly the same.
    drifted["population"] = drifted["population"] * rng.normal(1.10, 0.03, len(drifted))

    return drifted


def is_drifted(score, method, threshold):
    """
    Evidently uses two kinds of test, and they read in opposite directions:
    - p-value tests (e.g. 'K-S p_value', for smaller datasets): drift if score < threshold
    - distance tests (e.g. 'Wasserstein distance', for larger datasets): drift if score >= threshold
    """
    if "p_value" in method:
        return score < threshold
    return score >= threshold


def run_drift_check(reference, current):
    """Run Evidently on every column and return (snapshot, summary dictionary)."""
    snapshot = Report(metrics=[DataDriftPreset()]).run(
        reference_data=reference, current_data=current
    )
    result = snapshot.dict()

    # First metric: overall count and share of drifted columns.
    overall = result["metrics"][0]["value"]

    # Every metric after that: one column each.
    features = {}
    for metric in result["metrics"][1:]:
        cfg = metric["config"]
        score = float(metric["value"])
        features[cfg["column"]] = {
            "drifted": bool(is_drifted(score, cfg["method"], cfg["threshold"])),
            "score": round(score, 4),
            "method": cfg["method"],
            "threshold": cfg["threshold"],
        }

    summary = {
        "total_features": len(features),
        "drifted_features": int(overall["count"]),
        "drift_share": round(float(overall["share"]), 3),
        "features": features,
    }
    return snapshot, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--no-drift",
        action="store_true",
        help="Compare against the unchanged held-out rows (control run).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg, mon_cfg = config["data"], config["monitoring"]
    threshold = mon_cfg["drift_share_threshold"]

    # Reference = the training rows; production = the held-out rows. Target excluded:
    # in production you don't know the true house value yet, only the features.
    df = load_data(data_cfg["path"], data_cfg.get("source_url"))
    reference, production, _, _ = split_train_test(
        df, test_size=data_cfg["test_size"], random_state=data_cfg["random_state"]
    )
    label = "no drift (control)" if args.no_drift else "simulated drift"
    if not args.no_drift:
        production = simulate_drift(production, random_state=data_cfg["random_state"])

    snapshot, summary = run_drift_check(reference, production)

    # Save the HTML report and the numbers.
    os.makedirs(mon_cfg["reports_dir"], exist_ok=True)
    suffix = "control" if args.no_drift else "drift"
    html_path = os.path.join(mon_cfg["reports_dir"], f"drift_report_{suffix}.html")
    json_path = os.path.join(mon_cfg["reports_dir"], f"drift_summary_{suffix}.json")
    snapshot.save_html(html_path)
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print the summary.
    print(f"Drift check: training data vs production data ({label})")
    print(f"Reference rows: {len(reference):,} | Production rows: {len(production):,}\n")
    print(f"{'Feature':<20}{'Score':>10}  {'Test':<32}{'Drifted'}")
    print("-" * 72)
    for name, info in sorted(
        summary["features"].items(), key=lambda kv: not kv[1]["drifted"]
    ):
        flag = "YES" if info["drifted"] else "no"
        print(f"{name:<20}{info['score']:>10.4f}  {info['method']:<32}{flag}")

    share = summary["drift_share"]
    print(
        f"\n{summary['drifted_features']} of {summary['total_features']} features drifted "
        f"(drift share {share:.0%}, threshold {threshold:.0%})"
    )
    print(f"HTML report: {html_path}")
    print(f"Summary:     {json_path}")

    if share > threshold:
        print("\nALERT: drift share is above the threshold. Investigate and consider retraining.")
        sys.exit(1)
    print("\nOK: drift share is within the threshold.")


if __name__ == "__main__":
    main()
