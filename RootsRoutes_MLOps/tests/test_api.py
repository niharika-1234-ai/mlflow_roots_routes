from pathlib import Path
from unittest.mock import Mock

import pytest
from flask.testing import FlaskClient

import app as api_module
from app import create_app


@pytest.fixture
def client() -> FlaskClient:
    return api_module.app.test_client()


@pytest.fixture
def valid_request() -> dict[str, int]:
    return {
        "budget": 3000,
        "duration": 2,
        "nature": 5,
        "culture": 1,
        "adventure": 3,
        "eco": 5,
        "accessibility": 3,
        "top_k": 3,
    }


def test_root_returns_project_and_endpoint_information(client: FlaskClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    data = response.get_json()
    assert data["api_name"] == "Roots & Routes Tourism Recommendation API"
    assert data["project_title"] == (
        "An End-to-End MLOps Framework for Intelligent Tourism Recommendations"
    )
    assert data["status"] == "ready"
    assert {endpoint["path"] for endpoint in data["endpoints"]} == {
        "/",
        "/health",
        "/predict",
    }


def test_health_reports_loaded_model_version(client: FlaskClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {
        "status": "healthy",
        "model_loaded": True,
        "model_version": "1.0.0",
    }


def test_valid_prediction_uses_loaded_model_and_returns_expected_fields(
    client: FlaskClient,
    valid_request: dict[str, int],
) -> None:
    response = client.post("/predict", json=valid_request)

    assert response.status_code == 200
    data = response.get_json()
    assert data["model_version"] == "1.0.0"
    assert data["count"] == 3
    assert len(data["recommendations"]) == 3
    expected_fields = {
        "destination_name",
        "district",
        "category",
        "estimated_budget",
        "recommended_duration",
        "similarity_score",
        "recommendation_rank",
    }
    for rank, recommendation in enumerate(data["recommendations"], start=1):
        assert set(recommendation) == expected_fields
        assert recommendation["recommendation_rank"] == rank
        assert 0 <= recommendation["similarity_score"] <= 1


def test_missing_fields_return_clear_client_error(client: FlaskClient) -> None:
    response = client.post("/predict", json={"budget": 3000})

    assert response.status_code == 400
    assert "missing fields" in response.get_json()["error"]


@pytest.mark.parametrize(
    ("field", "value", "status_code", "message"),
    [
        ("budget", 0, 422, "positive"),
        ("budget", "3000", 400, "JSON number"),
        ("duration", -1, 422, "positive"),
        ("duration", False, 400, "JSON number"),
        ("nature", -1, 422, "between 0 and 5"),
        ("culture", 6, 422, "between 0 and 5"),
        ("adventure", "3", 400, "JSON number"),
        ("eco", 5.1, 422, "between 0 and 5"),
        ("accessibility", None, 400, "JSON number"),
    ],
)
def test_invalid_preference_values_return_clear_errors(
    client: FlaskClient,
    valid_request: dict[str, int],
    field: str,
    value: object,
    status_code: int,
    message: str,
) -> None:
    valid_request[field] = value  # type: ignore[typeddict-item]

    response = client.post("/predict", json=valid_request)

    assert response.status_code == status_code
    assert message in response.get_json()["error"]


@pytest.mark.parametrize(
    ("top_k", "status_code"),
    [(0, 422), (-1, 422), (1.5, 400), (True, 400), (11, 422)],
)
def test_invalid_top_k_is_rejected(
    client: FlaskClient,
    valid_request: dict[str, int],
    top_k: object,
    status_code: int,
) -> None:
    valid_request["top_k"] = top_k  # type: ignore[typeddict-item]

    response = client.post("/predict", json=valid_request)

    assert response.status_code == status_code
    assert "top_k" in response.get_json()["error"]


@pytest.mark.parametrize(
    ("body", "content_type", "status_code"),
    [
        ("{not-json", "application/json", 400),
        ("", "application/json", 400),
        ("{}", "text/plain", 415),
    ],
)
def test_invalid_or_missing_json_is_rejected(
    client: FlaskClient,
    body: str,
    content_type: str,
    status_code: int,
) -> None:
    response = client.post(
        "/predict",
        data=body,
        content_type=content_type,
    )

    assert response.status_code == status_code
    assert isinstance(response.get_json()["error"], str)


def test_missing_content_type_is_rejected(client: FlaskClient) -> None:
    response = client.post("/predict", data="{}")

    assert response.status_code == 415
    assert "Content-Type" in response.get_json()["error"]


def test_missing_model_reports_unhealthy_without_exposing_traceback(
    tmp_path: Path,
    valid_request: dict[str, int],
) -> None:
    unavailable_app = create_app(tmp_path / "missing-model")
    client = unavailable_app.test_client()

    health_response = client.get("/health")
    prediction_response = client.post("/predict", json=valid_request)

    assert health_response.status_code == 503
    assert health_response.get_json()["model_loaded"] is False
    assert health_response.get_json()["model_version"] is None
    assert prediction_response.status_code == 503
    assert "Traceback" not in prediction_response.get_data(as_text=True)
    assert "unavailable" in prediction_response.get_json()["error"]


def test_internal_prediction_error_returns_generic_json(
    client: FlaskClient,
    valid_request: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        api_module,
        "recommend_destinations",
        Mock(side_effect=RuntimeError("internal implementation detail")),
    )

    response = client.post("/predict", json=valid_request)

    assert response.status_code == 500
    assert response.get_json() == {
        "error": "An internal server error occurred."
    }
    assert "internal implementation detail" not in response.get_data(as_text=True)
