# California Housing Price Prediction: an end-to-end MLOps pipeline

This project takes a simple house-price model and builds the infrastructure a real ML team
would need around it: data versioning, experiment tracking, automated tests, a CI/CD pipeline
and drift monitoring. The model is deliberately simple; the focus is on the practices and
automation surrounding it.

| Part | Tool | Where |
|---|---|---|
| Code and data versioning | Git + DVC | `data/housing.csv.dvc`, `.dvc/`, `dvc-storage/` |
| Configuration | YAML | `configs/config.yaml`, `configs/experiments.yaml` |
| Experiment tracking | MLflow | `src/train.py`, `src/run_experiments.py`, `src/compare_experiments.py` |
| Testing | pytest | `tests/` |
| CI/CD | GitHub Actions | `.github/workflows/ml-pipeline.yml` |
| Drift monitoring | Evidently | `src/monitor_drift.py`, `MONITORING.md` |

## Dataset

**California Housing** (1990 US Census), in the CSV version used in Aurélien Géron's
*Hands-On Machine Learning* ([source](https://github.com/ageron/handson-ml2/tree/master/datasets/housing)).
This version is used instead of scikit-learn's `fetch_california_housing` because it meets all
the project requirements without simulation:

- 20,640 rows, one per census district
- 9 features: 8 numeric (location, house age, rooms, bedrooms, population, households, median income)
  and 1 categorical (`ocean_proximity`)
- Real missing values: 207 blanks in `total_bedrooms`

**Task:** regression. Predict `median_house_value` (the district's median house price, in US dollars,
capped at $500,001).

## Project structure

```
mlops-housing/
├── .github/workflows/ml-pipeline.yml   # CI/CD: test job, then train job
├── configs/
│   ├── config.yaml                     # paths, model settings, thresholds, MLflow, monitoring
│   └── experiments.yaml                # the five experiment configurations
├── data/
│   └── housing.csv.dvc                 # DVC pointer file (the CSV itself is not in Git)
├── dvc-storage/                        # the DVC remote: a small folder inside the repo
├── src/
│   ├── preprocess.py                   # loading, validation, train/test split, preprocessing
│   ├── train.py                        # cross-validation + MLflow logging + threshold check
│   ├── evaluate.py                     # metrics, cross-validation, threshold check
│   ├── run_experiments.py              # runs all five experiments
│   ├── compare_experiments.py          # ranks runs by CV, tests the best one once
│   ├── monitor_drift.py                # Evidently drift check
│   └── get_data.py                     # backup: downloads the data if dvc pull isn't possible
├── tests/
│   ├── test_preprocess.py              # unit tests (9)
│   ├── test_data.py                    # data validation tests (7)
│   ├── test_model.py                   # model validation tests (6)
│   └── test_drift.py                   # drift monitoring tests (4)
├── MONITORING.md                       # drift analysis write-up
├── pytest.ini
└── requirements.txt                    # pinned versions
```

## Setup

Developed and tested with **Python 3.14** (the CI pipeline uses the same version).

1. Clone the repository and enter it:
   ```
   git clone https://github.com/katringorham/mlops-housing.git
   cd mlops-housing
   ```
2. Create and activate a virtual environment (optional, but recommended):
   ```
   python -m venv .venv
   source .venv/bin/activate        # on Windows: .venv\Scripts\activate
   ```
3. Install the pinned dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Get the data with DVC:
   ```
   dvc pull
   ```
   The DVC remote is the `dvc-storage/` folder inside this repository (configured in `.dvc/config`
   as `../dvc-storage`), so `dvc pull` works on any fresh clone with no credentials. DVC copies the
   CSV into `data/` and checks it against the md5 fingerprint in `data/housing.csv.dvc`.
   The CI pipeline gets its data the same way.

   Backup, if DVC isn't installed: `python -m src.get_data` downloads the public copy of the dataset
   and checks it against the same md5 fingerprint.

All commands are run from the project's main folder. Scripts are run as modules
(`python -m src.train`) so they can import each other.

## Training

```
python -m src.train
```

Reads every setting from `configs/config.yaml`, splits the data 80/20 into training and test rows,
and scores the model with **5-fold cross-validation on the training rows only**. The test rows are
not touched. It then fits the model on all the training rows and logs to MLflow: the hyperparameters,
the data version (the DVC md5 hash), the cross-validation RMSE, MAE, R² and RMSE spread across folds,
and the fitted model (preprocessing included) via `mlflow.sklearn.log_model()`.

It then checks the cross-validation scores against the minimum thresholds in the config
(R² ≥ 0.70, RMSE ≤ $65,000) and **exits with code 1 if either is missed**, which fails the CI pipeline.

## Experiments

```
python -m src.run_experiments
python -m src.compare_experiments
```

`run_experiments` trains the five configurations in `configs/experiments.yaml`, each as its own
MLflow run scored by cross-validation. `compare_experiments` then does three things, in order:

1. **Rank** all runs with `mlflow.search_runs()` by cross-validation RMSE, the primary metric.
   The test set plays no part in this.
2. **Select** the run with the lowest cross-validation RMSE.
3. **Test** that one model on the held-out test set, once. This is the final reported result.
   The test scores are logged to that run, which is tagged `final_model=true`. The script exits
   with code 1 if the test scores miss the thresholds.

**Model selection (5-fold cross-validation on the 16,512 training rows):**

| Run | Model | CV RMSE (± across folds) | CV MAE | CV R² |
|---|---|---|---|---|
| **gradient_boosting** | Gradient boosting, 300 trees, depth 5 | **$47,591 (± $1,257)** | **$31,771** | **0.831** |
| forest_large | Random forest, 150 trees, depth 20 | $49,361 (± $1,114) | $32,281 | 0.818 |
| forest_medium | Random forest, 100 trees, depth 12 | $51,412 (± $1,200) | $34,459 | 0.802 |
| forest_small | Random forest, 50 trees, depth 6 | $64,043 (± $1,236) | $45,310 | 0.693 |
| linear_baseline | Linear regression | $68,604 (± $1,325) | $49,667 | 0.648 |

**Final result: the selected model (gradient_boosting) on the held-out test set (4,128 rows):**
RMSE **$47,388**, MAE **$31,379**, R² **0.829**. This is close to its cross-validation estimate
($47,591), so the cross-validation scores were a reliable guide to performance on unseen data.

To browse the runs in the MLflow web interface:
```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
then open http://localhost:5000.

## Tests

```
pytest tests/ -v
```

26 tests at four levels:

- **Unit tests** (`test_preprocess.py`): missing values are filled (including a check of the exact
  median), the categorical column is one-hot encoded, unseen categories don't crash, functions
  don't modify the original DataFrame, and invalid input raises clear errors.
- **Data validation** (`test_data.py`): expected columns, enough rows, target within its known range,
  coordinates inside California, numeric features in plausible ranges, only known categories,
  missing values only where expected.
- **Model validation** (`test_model.py`): predictions have the right type and shape, the model beats
  a minimum performance threshold and clearly beats guessing the average, and cross-validation
  returns the expected scores without fitting the original model.
- **Drift monitoring** (`test_drift.py`): drift scores are read in the right direction, identical
  data shows no drift, and simulated drift is detected.

## CI/CD pipeline

`.github/workflows/ml-pipeline.yml` runs on every push to `main` and every pull request targeting `main`.

1. **test** job: installs dependencies, gets the data with `dvc pull`, runs the full pytest suite.
2. **train** job (`needs: test`, so it only runs if every test passed): installs dependencies,
   gets the data with `dvc pull`, trains the model with cross-validation and fails if it misses
   the thresholds.

Run history: see the repository's **Actions** tab.

## Drift monitoring

```
python -m src.monitor_drift              # simulated production drift: expect an alert, exit code 1
python -m src.monitor_drift --no-drift   # unchanged held-out data (control): expect OK, exit code 0
```

Compares the training data (reference) with simulated production data using Evidently's
`DataDriftPreset` on all features. It prints which features drifted and the overall drift share, saves
an HTML report and a JSON summary to `reports/`, and exits with code 1 if the drift share is above
`monitoring.drift_share_threshold` (30%) in the config.

The written analysis (which features drifted and why, the likely effect on the model, and the
recommended action) is in [MONITORING.md](MONITORING.md).