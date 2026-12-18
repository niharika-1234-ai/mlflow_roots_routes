# Phase 4: MLflow experiment tracking

## What MLflow does here

MLflow is used to record repeatable training executions. Each call to the
training function creates a fresh run in the
`Jharkhand_Tourism_Recommendation` experiment. Runs record configuration
parameters, measured data/model diagnostics, and artifacts needed to inspect
or reproduce the training output.

MLflow tracking does not change the NearestNeighbors algorithm or create
supervised labels. The existing Joblib model and JSON configuration continue
to be saved under `models/`.

## What is logged

**Parameters** record the training setup: algorithm, cosine metric, model
version, neighbor count, default/example top-k values, destination count,
dataset SHA-256, Python and package versions, and whether a random seed was
used. NearestNeighbors is deterministic here, so no random seed is used.

**Metrics** are factual diagnostics, not accuracy or recommendation-quality
claims:

- destination, feature, category, and district counts;
- count of missing input values and dropped duplicate destinations;
- mean cosine distance from each destination to its nearest *other*
  destination in the indexed feature space.

No accuracy, precision, recall, hit rate, or NDCG is logged. There are no
ground-truth user relevance labels in the current dataset.

**Artifacts** include the Joblib bundle, `model_config.json`, the input
`tourism_dataset.csv`, and the training, preprocessing, and prediction source
files. The config contains the dataset hash and the library versions used.

## Local tracking storage

By default, tracking uses a SQLite database at `mlflow.db` in the project
root for experiment and run metadata. MLflow stores run artifacts in the
project-root `mlruns/` directory. Both are excluded from Git by `.gitignore`.
The Joblib bundle and config are also saved in `models/` and are not replaced
by the tracking copies.

You can supply another MLflow tracking URI to the training command with
`--tracking-uri`, for example a temporary file store when testing.

## Install, train, and start the UI (Windows Command Prompt)

From `RootsRoutes_MLOps/`, activate the project virtual environment and update
the dependencies:

```cmd
venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

Train the recommender. Every execution makes a new run:

```cmd
python -m src.train
```

Start the local tracking dashboard in a separate Command Prompt window, from
the project root with the same environment activated:

```cmd
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000>, then select
`Jharkhand_Tourism_Recommendation`.

## Comparing runs

Run `python -m src.train` again to create a second run. In the MLflow
experiment page, select the runs and choose **Compare** to inspect their
parameters, diagnostic metrics, and artifact links side by side. With the
same dataset and code the recommender is deterministic; repeated runs are
useful for verifying provenance and tracking, not evidence that quality
improved.

## Testing and evaluation status

`tests/test_mlflow_tracking.py` uses a temporary tracking directory and checks
that two training executions create distinct finished runs with the expected
parameters, diagnostic metrics, and model/config/dataset/source artifacts.
These are tracking integration tests. They do not measure recommendation
quality.
