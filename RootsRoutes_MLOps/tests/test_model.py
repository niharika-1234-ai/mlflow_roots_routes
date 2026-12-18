from typing import Any

import pytest
import pandas as pd

from src.predict import (
    NoRecommendationsError,
    load_model,
    recommend_destinations,
)
from src.train import FEATURE_COLUMNS, train_model, transform_features


@pytest.fixture(scope="module")
def trained_model(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    model_dir = tmp_path_factory.mktemp("model-artifacts")
    train_model(
        output_dir=model_dir,
        tracking_uri=f"sqlite:///{(model_dir / 'tracking.db').as_posix()}",
    )
    return load_model(model_dir)


@pytest.fixture
def preferences() -> dict[str, float]:
    return {
        "budget": 3000,
        "duration": 2,
        "nature_preference": 5,
        "culture_preference": 1,
        "adventure_preference": 3,
        "eco_preference": 5,
        "accessibility_preference": 3,
    }


def test_model_loading(trained_model: dict[str, Any]) -> None:
    assert trained_model["config"]["algorithm"] == (
        "sklearn.neighbors.NearestNeighbors"
    )
    assert trained_model["config"]["metric"] == "cosine"
    assert len(trained_model["destination_records"]) == 10


def test_recommendations_have_expected_fields_and_valid_similarities(
    trained_model: dict[str, Any],
    preferences: dict[str, float],
) -> None:
    recommendations = recommend_destinations(
        preferences,
        top_k=3,
        model=trained_model,
    )

    assert len(recommendations) == 3
    assert [item["recommendation_rank"] for item in recommendations] == [1, 2, 3]
    assert all(
        set(item)
        == {
            "recommendation_rank",
            "destination_name",
            "district",
            "category",
            "estimated_budget",
            "recommended_duration",
            "similarity_score",
        }
        for item in recommendations
    )
    assert all(0 <= item["similarity_score"] <= 1 for item in recommendations)
    assert all(item["estimated_budget"] <= preferences["budget"] for item in recommendations)
    assert [
        item["similarity_score"] for item in recommendations
    ] == sorted(
        (item["similarity_score"] for item in recommendations),
        reverse=True,
    )


def test_top_k_five_returns_five_results(
    trained_model: dict[str, Any],
    preferences: dict[str, float],
) -> None:
    preferences["budget"] = 5000

    recommendations = recommend_destinations(
        preferences,
        top_k=5,
        model=trained_model,
    )

    assert len(recommendations) == 5


def test_large_profile_values_are_scaled_without_dominating(
    trained_model: dict[str, Any],
) -> None:
    profile = {
        "estimated_budget": 1_000_000_000,
        "recommended_duration": 100,
        "nature_score": 5,
        "culture_score": 5,
        "adventure_score": 5,
        "eco_score": 5,
        "accessibility_score": 5,
    }

    transformed = transform_features(
        pd.DataFrame([profile], columns=FEATURE_COLUMNS),
        trained_model["scaler"],
    )

    assert transformed.min() >= 0
    assert transformed.max() <= 1


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("budget", 0, "budget.*positive"),
        ("duration", 0, "duration.*positive"),
        ("nature_preference", -1, "nature_preference.*between 0 and 5"),
        ("culture_preference", 6, "culture_preference.*between 0 and 5"),
        ("eco_preference", float("nan"), "eco_preference.*finite"),
        ("adventure_preference", None, "adventure_preference.*finite"),
    ],
)
def test_invalid_preferences_raise_clear_errors(
    preferences: dict[str, float],
    field: str,
    value: object,
    message: str,
) -> None:
    preferences[field] = value  # type: ignore[assignment]

    with pytest.raises(ValueError, match=message):
        recommend_destinations(preferences)


def test_missing_preference_is_rejected(preferences: dict[str, float]) -> None:
    preferences.pop("eco_preference")

    with pytest.raises(ValueError, match="missing"):
        recommend_destinations(preferences)


def test_no_destination_within_budget_is_explicit(
    trained_model: dict[str, Any],
    preferences: dict[str, float],
) -> None:
    preferences["budget"] = 1

    with pytest.raises(NoRecommendationsError, match="No listed destination"):
        recommend_destinations(preferences, model=trained_model)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k_is_rejected(
    trained_model: dict[str, Any],
    preferences: dict[str, float],
    top_k: object,
) -> None:
    with pytest.raises(ValueError, match="top_k"):
        recommend_destinations(preferences, top_k=top_k, model=trained_model)  # type: ignore[arg-type]
