# Roots & Routes

**AI-Powered Smart & Sustainable Eco-Cultural Tourism Platform for Jharkhand**

Roots & Routes is an academic MLOps project for exploring a data-driven
recommendation system for eco-cultural tourism in Jharkhand. The project is
being prepared to meet the NHCE 24AIM54 MLOps SEE Evaluation SOP.

> **Current status:** Phase 6. The Flask API serves the saved content-based
> recommender, MLflow tracks training runs, and GitHub Actions checks code
> changes. Recommendation quality has not been evaluated against user
> relevance data.

## Planned MLOps architecture

1. **Documented data:** record source attribution, field meanings, estimated
   values, and limitations in `data/DATASET_DOCUMENTATION.md`.
2. **Reproducible training:** organize data preparation, feature processing,
   training, and evaluation as modular Python code under `src/`.
3. **Experiment tracking:** use MLflow to record training parameters,
   diagnostic metrics, artifacts, and individual model runs. Local tracking
   files and databases are excluded from Git.
4. **Model management:** save the trained model with Joblib and use MLflow
   model versioning/registry capabilities to track model versions.
5. **Application serving:** load the trained model in `app.py` and expose
   recommendations through a Flask REST API.
6. **Verification:** add focused tests under `tests/` and keep documented
   evaluation outputs in `reports/`.

The API is a backend only; no frontend or website integration is included.
Recommendation quality has not been evaluated against a ground-truth
relevance dataset, so no accuracy claim is made.

## Project layout

```text
RootsRoutes_MLOps/
├── .github/workflows/ # GitHub Actions CI workflow
├── data/          # Tourism CSV, source documentation, processed features
├── models/        # Joblib recommender bundle and versioned config
├── src/           # Preprocessing, training, and prediction modules
├── notebooks/     # Exploration and experiments
├── tests/         # Dataset, model, MLflow, and API tests
├── reports/       # Evaluation reports
├── screenshots/   # Project screenshots
├── app.py         # Flask REST API entry point
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

Open Command Prompt in this directory. If starting from the parent project
folder, enter:

```cmd
cd RootsRoutes_MLOps
```

Create and activate the virtual environment if it does not already exist:

```cmd
py -m venv venv
venv\Scripts\activate.bat
```

Install project dependencies:

```cmd
python -m pip install -r requirements.txt
```

The virtual environment is local to this project and is not committed to Git.

## Dataset preprocessing

The seed destination data and its documentation are in `data/`. The numeric
scores, trip durations, and budgets are manually assigned estimates, not
official ratings or measured records. See
[`data/DATASET_DOCUMENTATION.md`](data/DATASET_DOCUMENTATION.md) before using
the dataset.

With the virtual environment activated, run preprocessing from the project
root:

```cmd
python src\preprocess.py
```

This validates and encodes the CSV, prints a missing-value and duplicate
summary, and writes `data\processed\tourism_features.csv`. It does not train a
model or start a web application.

Run the focused dataset tests with:

```cmd
python -m pytest tests\test_dataset.py
```

## Train and query the recommender

The model uses Scikit-learn nearest neighbors with cosine distance on the
documented destination features. See
[`reports/model_development.md`](reports/model_development.md) for feature
scaling, artifact details, validation rules, and evaluation limitations.

Train the local model bundle and write its reproducibility configuration:

```cmd
python -m src.train
```

Generate three recommendations with a budget ceiling and 0-5 preference
scores:

```cmd
python -m src.predict --budget 3000 --duration 2 --nature 5 --culture 1 --adventure 3 --eco 5 --accessibility 3 --top-k 3
```

The saved model artifact and `models\model_config.json` are versioned project
outputs. Their recommendations are a prototype only; no accuracy or
recommendation-quality claim is made.

## MLflow tracking

Each training execution creates a new run in the
`Jharkhand_Tourism_Recommendation` experiment. The local tracking data is stored
in the ignored SQLite database `mlflow.db`; MLflow artifacts are saved to the
ignored `mlruns/` directory. Train and start the dashboard from the project
root:

```cmd
python -m pip install -r requirements.txt
python -m src.train
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000> to inspect runs. See
[`reports/mlflow_tracking.md`](reports/mlflow_tracking.md) for what gets
logged, artifact locations, and run comparison instructions.

## Flask REST API

The API loads the existing Joblib model at startup; it does not retrain the
model. Start it from the project root in a separate Command Prompt window:

```cmd
venv\Scripts\activate.bat
python app.py
```

The API listens at <http://127.0.0.1:5001>, keeping it separate from the
MLflow dashboard on port 5000. See
[`reports/flask_api.md`](reports/flask_api.md) for endpoint details, request
examples, and PowerShell/Postman instructions.

Run all dataset, model, tracking, and API tests with:

```cmd
python -m pytest -q tests
```

## CI/CD with GitHub Actions

CI (continuous integration) automatically installs the project dependencies
and runs the tests when code is pushed or a pull request is opened or updated.
The workflow is in `.github/workflows/ci.yml`. It uses Ubuntu and Python 3.13,
uses the saved model required by the API tests (training only if either model
file is missing), then runs the full pytest suite. No GitHub secrets or
running MLflow UI are required. This phase adds automated testing, not
deployment.

To inspect results, open the separate project repository on GitHub, select
**Actions**, and open the run for your push or pull request. Expand the test
step to see pytest's output and failure details. Reproduce failures locally
with `python -m pytest -ra tests`.

This folder is currently nested inside another local Git repository. GitHub
Actions only discovers workflows at a repository's root, so publish
`RootsRoutes_MLOps` as its own repository for this workflow to run separately.
A status badge will be added after that repository URL is available. See
[`reports/ci_cd.md`](reports/ci_cd.md) for workflow details and troubleshooting.
