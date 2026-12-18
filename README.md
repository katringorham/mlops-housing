# California Housing Price Prediction: an end-to-end MLOps pipeline

This project takes a simple house-price model and builds the infrastructure a real ML team
would need around it: data versioning, experiment tracking, automated tests, a CI/CD pipeline
and drift monitoring. The model is deliberately simple; the focus is on the practices and
automation surrounding it.

| Part | Tool | Where |
|---|---|---|
| Code and data versioning | Git + DVC | `data/housing.csv.dvc`, `.dvc/` |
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
├── src/
│   ├── preprocess.py                   # loading, validation, train/test split, preprocessing
│   ├── train.py                        # training + MLflow logging + threshold check
│   ├── evaluate.py                     # metrics (RMSE, MAE, R²) and threshold check
│   ├── run_experiments.py              # runs all five experiments
│   ├── compare_experiments.py          # mlflow.search_runs() to find the best run
│   ├── monitor_drift.py                # Evidently drift check
│   └── get_data.py                     # downloads the data if dvc pull isn't possible
├── tests/
│   ├── test_preprocess.py              # unit tests (9)
│   ├── test_data.py                    # data validation tests (7)
│   ├── test_model.py                   # model validation tests (5)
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
4. Get the data:
   ```
   dvc pull
   ```
   The DVC remote is a local folder (`/workspaces/dvc-storage`) on the development machine,
   so `dvc pull` only works there. On any other computer, run:
   ```
   python -m src.get_data
   ```
   This downloads the public copy of the dataset and checks its md5 fingerprint against the one
   recorded in `data/housing.csv.dvc`, so you get exactly the DVC-tracked version. (The tests and
   training script also download it automatically if it's missing.)

All commands are run from the project's main folder. Scripts are run as modules
(`python -m src.train`) so they can import each other.

## Training

```
python -m src.train
```

Reads every setting from `configs/config.yaml`, trains the model, and logs to MLflow:
the hyperparameters, the data version (the DVC md5 hash), RMSE, MAE and R², and the fitted model
(preprocessing included) via `mlflow.sklearn.log_model()`.

It then checks the model against the minimum thresholds in the config (R² ≥ 0.70, RMSE ≤ $65,000)
and **exits with code 1 if either is missed**, which fails the CI pipeline.

## Experiments

```
python -m src.run_experiments
python -m src.compare_experiments
```

`run_experiments` trains the five configurations in `configs/experiments.yaml`, each as its own
MLflow run. `compare_experiments` queries them with `mlflow.search_runs()` and picks the best run
by RMSE, the primary metric.

| Run | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| **gradient_boosting** | Gradient boosting, 300 trees, depth 5 | **$47,388** | **$31,379** | **0.829** |
| forest_large | Random forest, 150 trees, depth 20 | $48,871 | $31,592 | 0.818 |
| forest_medium | Random forest, 100 trees, depth 12 | $51,011 | $33,740 | 0.801 |
| forest_small | Random forest, 50 trees, depth 6 | $64,975 | $45,345 | 0.678 |
| linear_baseline | Linear regression | $70,059 | $50,670 | 0.625 |

To browse the runs in the MLflow web interface:
```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
then open http://localhost:5000.

## Tests

```
pytest tests/ -v
```

25 tests at four levels:

- **Unit tests** (`test_preprocess.py`): missing values are filled (including a check of the exact
  median), the categorical column is one-hot encoded, unseen categories don't crash, functions
  don't modify the original DataFrame, and invalid input raises clear errors.
- **Data validation** (`test_data.py`): expected columns, enough rows, target within its known range,
  coordinates inside California, numeric features in plausible ranges, only known categories,
  missing values only where expected.
- **Model validation** (`test_model.py`): predictions have the right type and shape, the model beats
  a minimum performance threshold and clearly beats guessing the average.
- **Drift monitoring** (`test_drift.py`): drift scores are read in the right direction, identical
  data shows no drift, and simulated drift is detected.

## CI/CD pipeline

`.github/workflows/ml-pipeline.yml` runs on every push to `main` and every pull request targeting `main`.

1. **test** job: installs dependencies, downloads the data and verifies it against the DVC hash,
   runs the full pytest suite.
2. **train** job (`needs: test`, so it only runs if every test passed): installs dependencies,
   downloads and verifies the data, trains the model and fails if it misses the thresholds.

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