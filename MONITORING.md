# Drift monitoring analysis

## Setup

- **Reference data:** the 16,512 training rows (the 80% split the model learned from).
- **Production data:** the 4,128 held-out rows, with simulated changes that mimic house data
  collected about two years after training (`simulate_drift` in `src/monitor_drift.py`):
  - `median_income` up about 25% (inflation and wage growth)
  - `housing_median_age` up 5 years (buildings got older, little new construction)
  - 20% of coastal districts relabelled `INLAND` in `ocean_proximity` (people priced out of the coast)
  - `population` up about 10%
- **Test:** Evidently's `DataDriftPreset` on all 9 features. With more than 1,000 rows it uses a
  distance between the two distributions: normed Wasserstein distance for numeric features and
  Jensen-Shannon distance for `ocean_proximity`, with a feature flagged as drifted at 0.1 or above.
- **Alert rule:** the script exits with code 1 if more than 30% of features drift
  (`monitoring.drift_share_threshold` in `configs/config.yaml`).
- **Control run:** `python -m src.monitor_drift --no-drift` compares against the unchanged held-out
  rows. Result: 0 of 9 features drifted (all scores 0.015–0.032), which confirms the random
  80/20 split itself produces no false alarms.

## Results

| Feature | Drift score | Drifted? |
|---|---|---|
| median_income | 0.473 | Yes |
| housing_median_age | 0.381 | Yes |
| population | 0.125 | Yes |
| ocean_proximity | 0.103 | Yes |
| longitude, latitude, total_rooms, total_bedrooms, households | 0.016–0.032 | No |

**4 of 9 features drifted (44%), above the 30% threshold, so the check fails with exit code 1.**

## 1. Which features showed drift and why?

Exactly the four features changed in the simulation, and none of the others. That shows the
check catches real changes without flagging stable columns.

- `median_income` drifted most (0.473): the whole distribution moved up by about a quarter.
- `housing_median_age` (0.381): every district aged 5 years, and many hit the dataset's
  52-year cap, so the shape of the distribution changed as well as its centre.
- `population` (0.125): a smaller, 10% shift, enough to cross the threshold.
- `ocean_proximity` (0.103): the share of `INLAND` districts rose. This only just crossed the
  0.1 threshold, so a slightly smaller move inland would not have been flagged on its own.

In real life, these would correspond to wage inflation, an ageing housing stock, and people
moving inland because of coastal prices.

## 2. Would this drift likely affect model performance?

Yes, seriously. The drifted features are the ones the model relies on most. In the best model
(gradient boosting), the share of the model's decisions based on each feature (feature importance) is:

| Feature | Importance |
|---|---|
| median_income | 0.53 |
| ocean_proximity = INLAND | 0.15 |
| longitude / latitude | 0.10 / 0.08 |
| housing_median_age | 0.04 |
| population | 0.03 |

Income alone drives over half of the model's predictions, and it drifted the most. On the drifted
rows, the model's average predicted value rose from about $205,500 to $226,900 (+10%).

Whether that is right depends on why incomes rose. If house prices rose with incomes, some
of the increase is correct. If incomes rose mainly through inflation while real prices stayed
flat, the model is now overpricing. Measured against the original prices, the error would grow
from $47,388 to $61,954 RMSE, about 31% worse. The model learned the link between income and price
from older data, and it has no way to know which of these is true.

## 3. What action would you recommend?

**Investigate first, then retrain.**

1. **Investigate:** confirm the shifts are real and not a data pipeline problem (for example,
   income reported in a different unit, or a change in how districts are labelled). A sudden
   25% jump in income is worth checking before acting on it.
2. **Get recent true prices:** collect actual sale prices for a sample of new districts and
   measure the model's real error. That shows whether drift is actually hurting predictions.
3. **Retrain:** because the most important feature drifted strongly, retrain on recent data
   (track the new file with `dvc add`, run the experiments again, compare in MLflow) and deploy
   the new model only if it beats the current one on recent data.
4. **Keep monitoring:** run this check on a schedule (e.g. a weekly GitHub Actions job), and
   watch `median_income` and `ocean_proximity` most closely, since they matter most to the model.
