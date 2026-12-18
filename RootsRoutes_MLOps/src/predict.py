"""Load the fitted recommender and create validated top-k recommendations."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from src.train import (
    CONFIG_FILENAME,
    DEFAULT_MODEL_DIR,
    FEATURE_COLUMNS,
    MODEL_FILENAME,
    transform_features,
)


USER_INPUT_FIELDS = (
    "budget",
    "duration",
    "nature_preference",
    "culture_preference",
    "adventure_preference",
    "eco_preference",
    "accessibility_preference",
)
PREFERENCE_TO_FEATURE = {
    "budget": "estimated_budget",
    "duration": "recommended_duration",
    "nature_preference": "nature_score",
    "culture_preference": "culture_score",
    "adventure_preference": "adventure_score",
    "eco_preference": "eco_score",
    "accessibility_preference": "accessibility_score",
}
SCORE_PREFERENCE_FIELDS = USER_INPUT_FIELDS[2:]
class NoRecommendationsError(ValueError):
    """Raised when a valid budget cannot afford any listed destination."""


def validate_preferences(preferences: Mapping[str, object]) -> dict[str, float]:
    """Validate all profile fields and normalize accepted values to floats."""
    if not isinstance(preferences, Mapping):
        raise ValueError("Preferences must be supplied as a mapping.")

    missing = sorted(set(USER_INPUT_FIELDS) - set(preferences))
    unexpected = sorted(set(preferences) - set(USER_INPUT_FIELDS))
    if missing or unexpected:
        raise ValueError(
            f"Preference fields mismatch; missing={missing}, unexpected={unexpected}."
        )

    validated: dict[str, float] = {}
    for field in USER_INPUT_FIELDS:
        value = preferences[field]
        if isinstance(value, bool):
            raise ValueError(f"'{field}' must be a finite number, not a boolean.")
        try:
            numeric_value = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise ValueError(f"'{field}' must be a finite number.") from error
        if not math.isfinite(numeric_value):
            raise ValueError(f"'{field}' must be a finite number.")
        validated[field] = numeric_value

    if validated["budget"] <= 0:
        raise ValueError("'budget' must be positive.")
    if validated["duration"] <= 0:
        raise ValueError("'duration' must be positive.")
    for field in SCORE_PREFERENCE_FIELDS:
        if not 0 <= validated[field] <= 5:
            raise ValueError(f"'{field}' must be between 0 and 5.")
    return validated


def load_model(model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, Any]:
    """Load the Joblib model bundle and check its required structure."""
    import joblib

    model_path = model_dir / MODEL_FILENAME
    config_path = model_dir / CONFIG_FILENAME
    if not model_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"Model artifacts not found in '{model_dir}'. "
            "Run `python -m src.train` first."
        )

    bundle = joblib.load(model_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    required_bundle_keys = {
        "format_version",
        "neighbors",
        "scaler",
        "destination_records",
        "config",
    }
    if not isinstance(bundle, dict) or not required_bundle_keys.issubset(bundle):
        raise ValueError(f"Model artifact '{model_path}' has an invalid structure.")
    if bundle["format_version"] != 1 or config != bundle["config"]:
        raise ValueError("Model bundle and model_config.json do not match.")
    records = bundle["destination_records"]
    if not isinstance(records, pd.DataFrame):
        raise ValueError("Model artifact contains invalid destination records.")
    if not set(FEATURE_COLUMNS).issubset(records.columns):
        raise ValueError("Model artifact is missing required destination features.")
    if not {"destination_name", "district", "category"}.issubset(records.columns):
        raise ValueError("Model artifact is missing destination display fields.")
    if len(records) != int(config.get("destination_count", -1)):
        raise ValueError("Model configuration destination count does not match model.")
    return bundle


def recommend_destinations(
    preferences: Mapping[str, object],
    top_k: int = 3,
    model: dict[str, Any] | None = None,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> list[dict[str, object]]:
    """Return affordable destinations ordered by cosine similarity."""
    validated = validate_preferences(preferences)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("'top_k' must be a positive integer.")

    bundle = model if model is not None else load_model(model_dir)
    records = bundle["destination_records"]
    affordable = records["estimated_budget"].le(validated["budget"]).to_numpy()
    if not affordable.any():
        raise NoRecommendationsError(
            "No listed destination is within the supplied budget; "
            "increase the budget or expand the dataset."
        )

    profile_values = {
        PREFERENCE_TO_FEATURE[field]: value
        for field, value in validated.items()
    }
    profile = pd.DataFrame([profile_values], columns=FEATURE_COLUMNS)
    query = transform_features(profile, bundle["scaler"])
    distances, indices = bundle["neighbors"].kneighbors(
        query,
        n_neighbors=len(records),
    )

    recommendations: list[dict[str, object]] = []
    for distance, index in zip(distances[0], indices[0]):
        if not affordable[index]:
            continue
        destination = records.iloc[int(index)]
        similarity = min(1.0, max(0.0, 1.0 - float(distance)))
        recommendations.append(
            {
                "recommendation_rank": len(recommendations) + 1,
                "destination_name": str(destination["destination_name"]),
                "district": str(destination["district"]),
                "category": str(destination["category"]),
                "estimated_budget": int(destination["estimated_budget"]),
                "recommended_duration": int(destination["recommended_duration"]),
                "similarity_score": round(similarity, 6),
            }
        )
        if len(recommendations) == top_k:
            break
    return recommendations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend affordable Jharkhand tourism destinations."
    )
    parser.add_argument(
        "--budget",
        type=float,
        required=True,
        help="Local budget in INR.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        required=True,
        help="Preferred days.",
    )
    parser.add_argument(
        "--nature",
        type=float,
        required=True,
        help="Nature preference, 0-5.",
    )
    parser.add_argument(
        "--culture",
        type=float,
        required=True,
        help="Culture preference, 0-5.",
    )
    parser.add_argument(
        "--adventure", type=float, required=True, help="Adventure preference, 0-5."
    )
    parser.add_argument(
        "--eco",
        type=float,
        required=True,
        help="Eco preference, 0-5.",
    )
    parser.add_argument(
        "--accessibility",
        type=float,
        required=True,
        help="Accessibility preference, 0-5.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of results (default: 3).",
    )
    arguments = parser.parse_args()

    preferences = {
        "budget": arguments.budget,
        "duration": arguments.duration,
        "nature_preference": arguments.nature,
        "culture_preference": arguments.culture,
        "adventure_preference": arguments.adventure,
        "eco_preference": arguments.eco,
        "accessibility_preference": arguments.accessibility,
    }
    recommendations = recommend_destinations(preferences, top_k=arguments.top_k)
    print(json.dumps(recommendations, indent=2))


if __name__ == "__main__":
    main()
