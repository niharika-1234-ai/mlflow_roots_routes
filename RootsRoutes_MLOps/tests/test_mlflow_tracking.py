import hashlib
from pathlib import Path

from mlflow.tracking import MlflowClient

from src.train import DEFAULT_INPUT_PATH, EXPERIMENT_NAME, train_model


def _artifact_paths(
    client: MlflowClient,
    run_id: str,
    artifact_directory: str = "",
) -> set[str]:
    paths: set[str] = set()
    for artifact in client.list_artifacts(run_id, artifact_directory):
        if artifact.is_dir:
            paths.update(_artifact_paths(client, run_id, artifact.path))
        else:
            paths.add(artifact.path)
    return paths


def test_training_logs_new_runs_with_params_metrics_and_artifacts(
    tmp_path: Path,
) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    results = [
        train_model(
            dataset_path=DEFAULT_INPUT_PATH,
            output_dir=tmp_path / f"model-{run_number}",
            tracking_uri=tracking_uri,
        )
        for run_number in (1, 2)
    ]

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])

    assert len(runs) == 2
    assert len({result["run_id"] for result in results}) == 2
    for result in results:
        run = client.get_run(result["run_id"])
        assert run.info.status == "FINISHED"
        assert run.data.params["algorithm"] == (
            "sklearn.neighbors.NearestNeighbors"
        )
        assert run.data.params["similarity_metric"] == "cosine"
        assert run.data.params["model_version"] == "1.0.0"
        assert run.data.params["default_top_k"] == "3"
        assert run.data.params["example_top_k"] == "5"
        assert run.data.params["random_seed"] == "not_used"
        assert run.data.params["destination_count"] == "10"
        assert run.data.params["dataset_sha256"] == hashlib.sha256(
            DEFAULT_INPUT_PATH.read_bytes()
        ).hexdigest()
        for parameter in (
            "python_version",
            "mlflow_version",
            "numpy_version",
            "pandas_version",
            "scikit_learn_version",
            "joblib_version",
        ):
            assert run.data.params[parameter]

        assert run.data.metrics["destination_count"] == 10
        assert run.data.metrics["feature_count"] == 7
        assert run.data.metrics["input_missing_value_count"] == 0
        assert run.data.metrics["mean_nearest_other_cosine_distance"] >= 0
        assert not any("accuracy" in key for key in run.data.metrics)

        artifacts = _artifact_paths(client, result["run_id"])
        assert "model/tourism_recommender.joblib" in artifacts
        assert "configuration/model_config.json" in artifacts
        assert "dataset/tourism_dataset.csv" in artifacts
        assert "source/train.py" in artifacts
        assert "source/preprocess.py" in artifacts
        assert "source/predict.py" in artifacts
