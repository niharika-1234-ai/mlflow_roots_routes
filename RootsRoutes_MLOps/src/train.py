"""Fit and save a cosine-similarity nearest-neighbor tourism recommender."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import MaxAbsScaler

from src.preprocess import (
    DEFAULT_INPUT_PATH,
    SCORE_COLUMNS,
    load_and_preprocess,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "Jharkhand_Tourism_Recommendation"
MODEL_FILENAME = "tourism_recommender.joblib"
CONFIG_FILENAME = "model_config.json"

SCALER_COLUMNS = ["estimated_budget", "recommended_duration"]
FEATURE_COLUMNS = SCALER_COLUMNS + SCORE_COLUMNS
MODEL_VERSION = "1.0.0"
SCORE_SCALE = 5.0
DEFAULT_TOP_K = 3
EXAMPLE_TOP_K = 5


def _decode_one_hot_columns(
    processed: pd.DataFrame,
    prefix: str,
) -> list[str]:
    """Recover category labels from Phase 2's encoded columns for display."""
    prefix_marker = f"{prefix}_"
    encoded_columns = [
        column for column in processed.columns if column.startswith(prefix_marker)
    ]
    if not encoded_columns:
        raise ValueError(f"No one-hot encoded columns found for '{prefix}'.")

    encoded_values = processed[encoded_columns].to_numpy()
    if not np.all(encoded_values.sum(axis=1) == 1):
        raise ValueError(f"Expected exactly one encoded '{prefix}' value per row.")

    return [
        encoded_columns[index][len(prefix_marker) :]
        for index in encoded_values.argmax(axis=1)
    ]


def transform_features(
    records: pd.DataFrame,
    scaler: MaxAbsScaler,
) -> np.ndarray:
    """Apply the shared numeric scaling and 0-5 preference-score scaling."""
    missing_columns = sorted(set(FEATURE_COLUMNS) - set(records.columns))
    if missing_columns:
        raise ValueError(f"Feature data is missing columns: {missing_columns}")

    scaled_budget_duration = scaler.transform(
        records[SCALER_COLUMNS].astype(float)
    )
    # Cap out-of-catalogue user values so they cannot dominate cosine distance.
    scaled_budget_duration = np.clip(scaled_budget_duration, 0.0, 1.0)
    scaled_preferences = records[SCORE_COLUMNS].astype(float).to_numpy() / SCORE_SCALE
    transformed = np.column_stack([scaled_budget_duration, scaled_preferences])
    if not np.isfinite(transformed).all():
        raise ValueError("Feature transformation produced non-finite values.")
    return transformed


def _training_diagnostics(
    destination_records: pd.DataFrame,
    feature_matrix: np.ndarray,
    preprocessing_summary: dict[str, object],
) -> dict[str, float]:
    """Collect descriptive data diagnostics, not recommendation-quality scores."""
    missing_values = preprocessing_summary["missing_values_before"]
    metrics = {
        "destination_count": float(len(destination_records)),
        "feature_count": float(len(FEATURE_COLUMNS)),
        "category_count": float(destination_records["category"].nunique()),
        "district_count": float(destination_records["district"].nunique()),
        "input_missing_value_count": float(sum(missing_values.values())),
        "duplicate_destinations_removed": float(
            preprocessing_summary["duplicate_destinations_removed"]
        ),
    }

    if len(feature_matrix) > 1:
        distances = cosine_distances(feature_matrix)
        np.fill_diagonal(distances, np.inf)
        nearest_other_distances = distances.min(axis=1)
        metrics["mean_nearest_other_cosine_distance"] = float(
            nearest_other_distances.mean()
        )
    return metrics


def _fit_and_save_model(
    dataset_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_MODEL_DIR,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """Fit and persist the existing recommender, returning its tracking data."""
    processed, summary = load_and_preprocess(dataset_path)
    if processed.empty:
        raise ValueError("Cannot fit the recommender: no destinations remain.")

    scaler = MaxAbsScaler().fit(processed[SCALER_COLUMNS].astype(float))
    feature_matrix = transform_features(processed, scaler)

    neighbors = NearestNeighbors(
        n_neighbors=len(processed),
        metric="cosine",
        algorithm="brute",
    )
    neighbors.fit(feature_matrix)

    destination_records = processed[
        ["destination_name", *FEATURE_COLUMNS]
    ].copy()
    destination_records["category"] = _decode_one_hot_columns(processed, "category")
    destination_records["district"] = _decode_one_hot_columns(processed, "district")
    destination_records = destination_records.reset_index(drop=True)

    dataset_digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    try:
        dataset_reference = str(dataset_path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        dataset_reference = dataset_path.name
    config: dict[str, Any] = {
        "model_name": "roots_routes_content_knn",
        "model_version": MODEL_VERSION,
        "mlflow_experiment_name": EXPERIMENT_NAME,
        "algorithm": "sklearn.neighbors.NearestNeighbors",
        "metric": "cosine",
        "search_algorithm": "brute",
        "n_neighbors": int(len(processed)),
        "feature_columns": FEATURE_COLUMNS,
        "scaled_columns": SCALER_COLUMNS,
        "score_scale": SCORE_SCALE,
        "default_top_k": DEFAULT_TOP_K,
        "example_top_k": EXAMPLE_TOP_K,
        "random_seed": None,
        "budget_policy": "exclude destinations with estimated_budget above user budget",
        "destination_count": int(len(destination_records)),
        "dataset_path": dataset_reference,
        "dataset_sha256": dataset_digest,
        "library_versions": {
            "python": platform.python_version(),
            "mlflow": mlflow.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "preprocessing_summary": summary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "format_version": 1,
        "neighbors": neighbors,
        "scaler": scaler,
        "destination_records": destination_records,
        "config": config,
    }
    model_path = output_dir / MODEL_FILENAME
    config_path = output_dir / CONFIG_FILENAME
    joblib.dump(bundle, model_path, compress=3)
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    result = {
        "model_path": str(model_path),
        "config_path": str(config_path),
        "destination_count": int(len(destination_records)),
        "model_version": MODEL_VERSION,
        "dataset_sha256": dataset_digest,
    }
    diagnostics = _training_diagnostics(destination_records, feature_matrix, summary)
    return result, bundle, diagnostics


def train_model(
    dataset_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_MODEL_DIR,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Fit, save, and track one fresh run in the tourism MLflow experiment."""
    previous_tracking_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri or DEFAULT_TRACKING_URI)
    try:
        experiment = mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run(
            run_name=f"tourism-knn-v{MODEL_VERSION}",
        ) as active_run:
            result, bundle, diagnostics = _fit_and_save_model(
                dataset_path,
                output_dir,
            )
            config = bundle["config"]
            versions = config["library_versions"]
            mlflow.log_params(
                {
                    "algorithm": config["algorithm"],
                    "similarity_metric": config["metric"],
                    "model_version": config["model_version"],
                    "n_neighbors": config["n_neighbors"],
                    "default_top_k": config["default_top_k"],
                    "example_top_k": config["example_top_k"],
                    "random_seed": "not_used",
                    "dataset_sha256": config["dataset_sha256"],
                    "destination_count": config["destination_count"],
                    "feature_count": len(config["feature_columns"]),
                    "python_version": versions["python"],
                    "mlflow_version": versions["mlflow"],
                    "numpy_version": versions["numpy"],
                    "pandas_version": versions["pandas"],
                    "scikit_learn_version": versions["scikit_learn"],
                    "joblib_version": versions["joblib"],
                }
            )
            mlflow.log_metrics(diagnostics)
            mlflow.set_tags(
                {
                    "experiment_name": EXPERIMENT_NAME,
                    "model_name": config["model_name"],
                    "dataset_sha256": config["dataset_sha256"],
                }
            )

            mlflow.log_artifact(result["model_path"], artifact_path="model")
            mlflow.log_artifact(result["config_path"], artifact_path="configuration")
            mlflow.log_artifact(str(dataset_path), artifact_path="dataset")
            mlflow.log_artifact(str(Path(__file__)), artifact_path="source")
            mlflow.log_artifact(
                str(Path(__file__).with_name("preprocess.py")),
                artifact_path="source",
            )
            mlflow.log_artifact(
                str(Path(__file__).with_name("predict.py")),
                artifact_path="source",
            )

            result["run_id"] = active_run.info.run_id
            result["experiment_id"] = experiment.experiment_id
            result["experiment_name"] = EXPERIMENT_NAME
            result["diagnostics"] = diagnostics
            return result
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit and save the Roots & Routes nearest-neighbor model."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Tourism dataset CSV (defaults to data/tourism_dataset.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Directory for Joblib model and JSON configuration.",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (defaults to the project-local mlruns directory).",
    )
    arguments = parser.parse_args()

    result = train_model(
        arguments.dataset,
        arguments.output_dir,
        tracking_uri=arguments.tracking_uri,
    )
    print(f"Model saved to: {result['model_path']}")
    print(f"Configuration saved to: {result['config_path']}")
    print(f"Destinations indexed: {result['destination_count']}")
    print(f"Model version: {result['model_version']}")
    print(f"Dataset SHA-256: {result['dataset_sha256']}")
    print(f"MLflow experiment: {result['experiment_name']}")
    print(f"MLflow run ID: {result['run_id']}")


if __name__ == "__main__":
    main()
