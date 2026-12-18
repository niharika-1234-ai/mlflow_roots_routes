"""Flask REST API for the saved Roots & Routes tourism recommender."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
from werkzeug.exceptions import BadRequest, HTTPException, InternalServerError

from src.predict import (
    NoRecommendationsError,
    load_model,
    recommend_destinations,
    validate_preferences,
)
from src.train import DEFAULT_MODEL_DIR


PROJECT_TITLE = "An End-to-End MLOps Framework for Intelligent Tourism Recommendations"
API_NAME = "Roots & Routes Tourism Recommendation API"
API_INPUT_FIELDS = {
    "budget",
    "duration",
    "nature",
    "culture",
    "adventure",
    "eco",
    "accessibility",
    "top_k",
}
PREFERENCE_FIELDS = (
    "budget",
    "duration",
    "nature",
    "culture",
    "adventure",
    "eco",
    "accessibility",
)
PREFERENCE_FIELD_MAP = {
    "budget": "budget",
    "duration": "duration",
    "nature": "nature_preference",
    "culture": "culture_preference",
    "adventure": "adventure_preference",
    "eco": "eco_preference",
    "accessibility": "accessibility_preference",
}


def _error_response(message: str, status_code: int) -> tuple[Any, int]:
    """Return all API errors in a small, consistent JSON response."""
    return jsonify({"error": message}), status_code


def _is_finite_json_number(value: object) -> bool:
    """Accept JSON numbers but not booleans, strings, or non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def create_app(model_dir: Path = DEFAULT_MODEL_DIR) -> Flask:
    """Create the API and load the existing model once during startup."""
    api = Flask(__name__)
    api.config["TOURISM_MODEL"] = None
    api.config["MODEL_VERSION"] = None

    try:
        model = load_model(model_dir)
    except (
        OSError,
        ValueError,
        EOFError,
        ImportError,
        AttributeError,
        KeyError,
        TypeError,
        pickle.UnpicklingError,
    ):
        api.logger.exception("Could not load the saved tourism recommender.")
    else:
        api.config["TOURISM_MODEL"] = model
        api.config["MODEL_VERSION"] = model["config"]["model_version"]

    @api.get("/")
    def index() -> tuple[Any, int]:
        model_loaded = api.config["TOURISM_MODEL"] is not None
        return jsonify(
            {
                "api_name": API_NAME,
                "project_title": PROJECT_TITLE,
                "status": "ready" if model_loaded else "model_unavailable",
                "endpoints": [
                    {"method": "GET", "path": "/", "purpose": "API information"},
                    {"method": "GET", "path": "/health", "purpose": "API health"},
                    {
                        "method": "POST",
                        "path": "/predict",
                        "purpose": "Recommend destinations",
                    },
                ],
            }
        ), 200

    @api.get("/health")
    def health() -> tuple[Any, int]:
        model_loaded = api.config["TOURISM_MODEL"] is not None
        response = {
            "status": "healthy" if model_loaded else "unhealthy",
            "model_loaded": model_loaded,
            "model_version": api.config["MODEL_VERSION"],
        }
        if not model_loaded:
            response["error"] = (
                "The trained model is unavailable. Check the model files in models/."
            )
        return jsonify(response), 200 if model_loaded else 503

    @api.post("/predict")
    def predict() -> tuple[Any, int]:
        if not request.is_json:
            return _error_response(
                "Content-Type must be application/json.",
                415,
            )
        try:
            payload = request.get_json()
        except BadRequest:
            return _error_response("Request body must contain valid JSON.", 400)
        if not isinstance(payload, dict):
            return _error_response("JSON request body must be an object.", 400)

        missing_fields = sorted(API_INPUT_FIELDS - payload.keys())
        unexpected_fields = sorted(payload.keys() - API_INPUT_FIELDS)
        if missing_fields or unexpected_fields:
            details = []
            if missing_fields:
                details.append(f"missing fields: {', '.join(missing_fields)}")
            if unexpected_fields:
                details.append(f"unexpected fields: {', '.join(unexpected_fields)}")
            return _error_response(
                "Invalid request fields (" + "; ".join(details) + ").",
                400,
            )

        for field in PREFERENCE_FIELDS:
            if not _is_finite_json_number(payload[field]):
                return _error_response(
                    f"'{field}' must be a finite JSON number.",
                    400,
                )

        top_k = payload["top_k"]
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            return _error_response("'top_k' must be a positive integer.", 400)

        preferences = {
            model_field: payload[api_field]
            for api_field, model_field in PREFERENCE_FIELD_MAP.items()
        }
        try:
            validated_preferences = validate_preferences(preferences)
        except ValueError as error:
            message = str(error)
            for api_field, model_field in PREFERENCE_FIELD_MAP.items():
                message = message.replace(f"'{model_field}'", f"'{api_field}'")
            return _error_response(message, 422)

        model = api.config["TOURISM_MODEL"]
        if model is None:
            return _error_response(
                "The trained model is unavailable. Check the model files in models/.",
                503,
            )

        destination_count = len(model["destination_records"])
        if top_k <= 0 or top_k > destination_count:
            return _error_response(
                f"'top_k' must be between 1 and {destination_count}.",
                422,
            )

        try:
            recommendations = recommend_destinations(
                validated_preferences,
                top_k=top_k,
                model=model,
            )
        except NoRecommendationsError as error:
            return _error_response(str(error), 422)
        except (ValueError, TypeError, KeyError):
            api.logger.exception("Recommendation generation failed.")
            return _error_response("Could not generate recommendations.", 500)

        return jsonify(
            {
                "model_version": api.config["MODEL_VERSION"],
                "count": len(recommendations),
                "recommendations": recommendations,
            }
        ), 200

    @api.errorhandler(HTTPException)
    def handle_http_error(error: HTTPException) -> tuple[Any, int]:
        return _error_response(error.description, error.code or 500)

    @api.errorhandler(InternalServerError)
    def handle_internal_server_error(
        error: InternalServerError,
    ) -> tuple[Any, int]:
        return _error_response(
            "An internal server error occurred.",
            error.code or 500,
        )

    return api


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
