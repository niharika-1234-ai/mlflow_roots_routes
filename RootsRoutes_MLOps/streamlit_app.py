"""Streamlit interface for the Roots & Routes Flask recommendation API."""

from __future__ import annotations

import math
import os
from html import escape
from typing import Any

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


st.set_page_config(
    page_title="Jharkhand Tourism Recommender",
    page_icon="🌿",
    layout="wide",
)

def _resolve_api_base_url() -> str:
    environment_url = os.getenv("API_URL", "").strip().rstrip("/")
    if environment_url:
        return environment_url

    try:
        secret_url = st.secrets.get("API_URL", "")
    except StreamlitSecretNotFoundError:
        secret_url = ""

    if isinstance(secret_url, str):
        secret_url = secret_url.strip().rstrip("/")
        if secret_url:
            return secret_url

    return "http://localhost:5001"


API_BASE_URL = _resolve_api_base_url()
HEALTH_TIMEOUT_SECONDS = 3
PREDICTION_TIMEOUT_SECONDS = 15
RECOMMENDATION_FIELDS = {
    "destination_name",
    "district",
    "category",
    "estimated_budget",
    "recommended_duration",
    "similarity_score",
    "recommendation_rank",
}


class APIResponseError(ValueError):
    """Raised when the API response is not in the expected format."""


def _is_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@st.cache_data(ttl=10, show_spinner=False)
def check_api_health() -> tuple[bool, str, str]:
    """Return API health, model version, and a user-friendly status message."""
    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=HEALTH_TIMEOUT_SECONDS,
        )
    except requests.Timeout:
        return False, "Unavailable", "The API health check timed out."
    except requests.ConnectionError:
        return (
            False,
            "Unavailable",
            "Cannot reach the Flask API. Start it with `python app.py`.",
        )
    except requests.RequestException:
        return False, "Unavailable", "The API health check could not be completed."

    try:
        health = response.json()
    except ValueError:
        return False, "Unavailable", "The API returned an invalid health response."

    if not isinstance(health, dict):
        return False, "Unavailable", "The API returned an invalid health response."

    model_version = health.get("model_version")
    if not isinstance(model_version, str) or not model_version:
        model_version = "Unavailable"

    if (
        response.status_code == 200
        and health.get("status") == "healthy"
        and health.get("model_loaded") is True
    ):
        return True, model_version, "Recommendation API is healthy."

    detail = health.get("error")
    if not isinstance(detail, str) or not detail:
        detail = f"The API health endpoint returned HTTP {response.status_code}."
    return False, model_version, detail


def _validate_recommendation_response(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise APIResponseError("The API response must be a JSON object.")

    recommendations = payload.get("recommendations")
    count = payload.get("count")
    model_version = payload.get("model_version")
    if not isinstance(recommendations, list):
        raise APIResponseError("The API response did not include a recommendation list.")
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count != len(recommendations)
    ):
        raise APIResponseError("The API returned an inconsistent recommendation count.")
    if not isinstance(model_version, str) or not model_version:
        raise APIResponseError("The API response did not include a model version.")

    for index, recommendation in enumerate(recommendations, start=1):
        if not isinstance(recommendation, dict):
            raise APIResponseError(f"Recommendation {index} is not a JSON object.")
        if not RECOMMENDATION_FIELDS.issubset(recommendation):
            raise APIResponseError(f"Recommendation {index} is missing required fields.")
        for field in ("destination_name", "district", "category"):
            if not isinstance(recommendation[field], str):
                raise APIResponseError(
                    f"Recommendation {index} has an invalid {field} value."
                )
        if (
            isinstance(recommendation["recommendation_rank"], bool)
            or not isinstance(recommendation["recommendation_rank"], int)
            or recommendation["recommendation_rank"] != index
        ):
            raise APIResponseError(
                f"Recommendation {index} has an invalid rank."
            )
        for field in (
            "estimated_budget",
            "recommended_duration",
            "similarity_score",
        ):
            if not _is_finite_number(recommendation[field]):
                raise APIResponseError(
                    f"Recommendation {index} has an invalid {field} value."
                )
        if recommendation["estimated_budget"] <= 0:
            raise APIResponseError(
                f"Recommendation {index} has an invalid estimated budget."
            )
        if recommendation["recommended_duration"] <= 0:
            raise APIResponseError(
                f"Recommendation {index} has an invalid duration."
            )
        if not 0 <= recommendation["similarity_score"] <= 1:
            raise APIResponseError(
                f"Recommendation {index} has an invalid similarity score."
            )

    return payload


def request_recommendations(preferences: dict[str, int]) -> dict[str, Any]:
    """Send preferences to Flask and validate the returned recommendation data."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json=preferences,
            timeout=PREDICTION_TIMEOUT_SECONDS,
        )
    except requests.Timeout as error:
        raise APIResponseError(
            "The recommendation request timed out. Please try again."
        ) from error
    except requests.ConnectionError as error:
        raise APIResponseError(
            "Cannot connect to the Flask API. Start it in a separate terminal "
            "with `python app.py`."
        ) from error
    except requests.RequestException as error:
        raise APIResponseError(
            "The recommendation request could not be completed."
        ) from error

    if not response.ok:
        raise APIResponseError(
            f"The API returned HTTP {response.status_code}. "
            "Check the entered values and API status."
        )

    try:
        result = response.json()
    except ValueError as error:
        raise APIResponseError(
            "The API returned a response that was not valid JSON."
        ) from error

    return _validate_recommendation_response(result)


def _render_recommendation_card(recommendation: dict[str, Any]) -> None:
    destination = escape(recommendation["destination_name"])
    district = escape(recommendation["district"])
    category = escape(recommendation["category"])
    rank = recommendation["recommendation_rank"]
    budget = float(recommendation["estimated_budget"])
    duration = float(recommendation["recommended_duration"])
    similarity = float(recommendation["similarity_score"])

    card_html = f"""
    <article class="recommendation-card">
      <div class="rank-label">RECOMMENDATION {rank}</div>
      <h3>{destination}</h3>
      <p class="destination-meta">📍 {district} <span>{category}</span></p>
      <div class="card-divider"></div>
      <div class="card-detail">
        <span>Estimated budget</span>
        <strong>₹{budget:,.0f}</strong>
      </div>
      <div class="card-detail">
        <span>Recommended duration</span>
        <strong>{duration:g} days</strong>
      </div>
      <div class="similarity-detail">
        <span>Model similarity</span>
        <strong>{similarity:.4f}</strong>
      </div>
    </article>
    """
    st.markdown(card_html, unsafe_allow_html=True)


st.markdown(
    """
    <style>
      .stApp {
        background: linear-gradient(145deg, #f3f8f3 0%, #ffffff 52%, #f7faf6 100%);
        color: #20372a;
      }
      [data-testid="stAppViewContainer"],
      [data-testid="stMain"],
      [data-testid="stSidebar"] {
        color: #20372a !important;
      }
      [data-testid="stMarkdownContainer"] h1,
      [data-testid="stMarkdownContainer"] h2,
      [data-testid="stMarkdownContainer"] h3,
      [data-testid="stMarkdownContainer"] p,
      [data-testid="stWidgetLabel"],
      [data-testid="stWidgetLabel"] p,
      [data-testid="stMetricLabel"],
      [data-testid="stMetricValue"],
      [data-testid="stSidebar"] label {
        color: #20372a !important;
      }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #385342 !important;
      }
      [data-testid="stNumberInput"] input,
      [data-testid="stSelectbox"] [role="combobox"],
      [data-testid="stSelectbox"] input {
        background-color: #ffffff !important;
        color: #20372a !important;
        border-color: #c8d8ca !important;
      }
      [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #20372a !important;
      }
      [data-testid="stSelectbox"] svg {
        fill: #385342;
      }
      [data-testid="stNumberInput"] button {
        background-color: #ffffff !important;
        color: #20372a !important;
      }
      .notice {
        padding: 0.9rem 1rem;
        margin: 0.75rem 0;
        border-radius: 12px;
        font-weight: 550;
      }
      .notice-info {
        background: #eaf3f8;
        border: 1px solid #c8dce8;
        color: #234a61 !important;
      }
      .notice-error {
        background: #fff0ef;
        border: 1px solid #f1c4c0;
        color: #922e28 !important;
      }
      header[data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.94);
      }
      header[data-testid="stHeader"] button {
        color: #20372a;
      }
      [data-testid="stSidebar"] {
        background: #edf5ee;
        border-right: 1px solid #dce9dd;
      }
      .hero-panel {
        padding: 2rem 2.2rem;
        border-radius: 22px;
        background: linear-gradient(115deg, #123f2a, #247448);
        color: #ffffff;
        box-shadow: 0 12px 30px rgba(18, 63, 42, 0.16);
        margin: 0.4rem 0 1.4rem 0;
      }
      .hero-panel h1 {
        color: #ffffff !important;
        margin: 0 0 0.35rem 0;
        font-size: clamp(1.9rem, 4vw, 2.7rem);
      }
      .hero-panel p {
        color: #e2f1e5 !important;
        font-size: 1.08rem;
        margin: 0;
      }
      .section-kicker {
        color: #26734d;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
      }
      .status-pill {
        display: inline-block;
        border-radius: 999px;
        padding: 0.38rem 0.78rem;
        font-weight: 650;
        font-size: 0.9rem;
      }
      .status-good {
        background: #e5f5e9;
        color: #176637;
        border: 1px solid #b9dfc2;
      }
      .status-bad {
        background: #fff0ef;
        color: #a52c26;
        border: 1px solid #f1c4c0;
      }
      .recommendation-card {
        height: 100%;
        min-height: 270px;
        padding: 1.25rem;
        border: 1px solid #dce9dd;
        border-radius: 18px;
        background: #ffffff;
        box-shadow: 0 8px 22px rgba(25, 72, 45, 0.08);
        margin: 0.35rem 0 0.8rem 0;
      }
      .rank-label {
        color: #26734d;
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.1em;
        margin-bottom: 0.8rem;
      }
      .recommendation-card h3 {
        color: #173d2b;
        font-size: 1.3rem;
        line-height: 1.25;
        margin: 0 0 0.5rem 0;
      }
      .destination-meta {
        color: #5b6d60;
        font-size: 0.9rem;
        margin-bottom: 1rem;
      }
      .destination-meta span {
        display: inline-block;
        margin-left: 0.35rem;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        background: #edf5ee;
        color: #276343;
        font-size: 0.78rem;
      }
      .card-divider {
        height: 1px;
        background: #e7eee8;
        margin: 0.85rem 0;
      }
      .card-detail, .similarity-detail {
        display: flex;
        justify-content: space-between;
        gap: 0.5rem;
        padding: 0.35rem 0;
        color: #647368;
        font-size: 0.88rem;
      }
      .card-detail strong, .similarity-detail strong {
        color: #213f2d;
        text-align: right;
      }
      .similarity-detail {
        margin-top: 0.5rem;
        padding-top: 0.7rem;
        border-top: 1px solid #e7eee8;
      }
      [data-testid="stFormSubmitButton"] button {
        background: #1d7145 !important;
        border-color: #1d7145 !important;
        color: #ffffff !important;
      }
      [data-testid="stFormSubmitButton"] button p {
        color: #ffffff !important;
      }
      [data-testid="stFormSubmitButton"] button:hover {
        background: #155936 !important;
        border-color: #155936 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero-panel">
      <h1>🌿 Jharkhand Tourism Recommender</h1>
      <p>Discover your perfect destination with Machine Learning</p>
    </section>
    """,
    unsafe_allow_html=True,
)

api_healthy, health_model_version, health_message = check_api_health()
status_class = "status-good" if api_healthy else "status-bad"
status_label = "API Healthy" if api_healthy else "API Unavailable"
st.markdown(
    f'<span class="status-pill {status_class}">● {status_label}</span> '
    f'<span style="color:#53665a">{escape(health_message)}'
    f" &nbsp;|&nbsp; Model version: {escape(health_model_version)}</span>",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div style="padding: 1.15rem 0 0.5rem 0">
      <div class="section-kicker">Plan a thoughtful getaway</div>
      <p style="color:#526458;max-width:850px">
        Tell us what matters for your trip. Your budget, duration, and travel
        preferences are sent to the Flask API, which uses the saved
        recommendation model to find matching destinations.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🌱 Your travel preferences")
    st.caption("Adjust your trip details, then ask the model for recommendations.")
    with st.form("travel_preferences"):
        budget = st.number_input(
            "Travel Budget (₹)",
            min_value=1,
            value=3000,
            step=500,
        )
        duration = st.number_input(
            "Trip Duration (days)",
            min_value=1,
            value=2,
            step=1,
        )
        nature = st.slider("Nature Preference", 1, 5, 5)
        culture = st.slider("Culture Preference", 1, 5, 3)
        adventure = st.slider("Adventure Preference", 1, 5, 3)
        eco = st.slider("Eco Preference", 1, 5, 5)
        accessibility = st.slider("Accessibility Preference", 1, 5, 3)
        top_k = st.selectbox("Number of Recommendations", [3, 5, 10], index=0)
        submitted = st.form_submit_button(
            "🔍 Get Recommendations",
            type="primary",
            use_container_width=True,
        )

preferences = {
    "budget": int(budget),
    "duration": int(duration),
    "nature": int(nature),
    "culture": int(culture),
    "adventure": int(adventure),
    "eco": int(eco),
    "accessibility": int(accessibility),
    "top_k": int(top_k),
}

if submitted:
    st.session_state["recommendation_result"] = None
    st.session_state["recommendation_error"] = None
    with st.spinner("Finding destinations that fit your travel style..."):
        try:
            st.session_state["recommendation_result"] = request_recommendations(
                preferences
            )
        except APIResponseError as error:
            st.session_state["recommendation_error"] = str(error)

st.markdown("### Your travel profile")
profile_rows = [
    ("Budget", f"₹{preferences['budget']:,}"),
    ("Duration", f"{preferences['duration']} days"),
    ("Nature", f"{preferences['nature']} / 5"),
    ("Culture", f"{preferences['culture']} / 5"),
    ("Adventure", f"{preferences['adventure']} / 5"),
    ("Eco", f"{preferences['eco']} / 5"),
    ("Accessibility", f"{preferences['accessibility']} / 5"),
    ("Results requested", str(preferences["top_k"])),
]
for row_start in range(0, len(profile_rows), 4):
    columns = st.columns(4)
    for column, (label, value) in zip(
        columns,
        profile_rows[row_start:row_start + 4],
    ):
        with column:
            st.metric(label, value)

if st.session_state.get("recommendation_error"):
    st.markdown(
        '<div class="notice notice-error">'
        f"{escape(st.session_state['recommendation_error'])}</div>",
        unsafe_allow_html=True,
    )

result = st.session_state.get("recommendation_result")
if result is not None:
    recommendations = result["recommendations"]
    st.markdown("### Recommended for you")
    st.caption(
        f"Model version {result['model_version']} · "
        f"{result['count']} recommendation(s) returned by the API"
    )
    if recommendations:
        for row_start in range(0, len(recommendations), 3):
            columns = st.columns(3)
            for column, recommendation in zip(
                columns,
                recommendations[row_start:row_start + 3],
            ):
                with column:
                    _render_recommendation_card(recommendation)
    else:
        st.markdown(
            '<div class="notice notice-info">'
            "The API returned no matching destinations for this preference set."
            "</div>",
            unsafe_allow_html=True,
        )
elif not st.session_state.get("recommendation_error"):
    st.markdown(
        '<div class="notice notice-info">'
        "Choose your preferences in the sidebar and select "
        "Get Recommendations to begin."
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown("---")
st.caption(
    "Recommendations are generated by the project's saved machine-learning model. "
    "Budget and destination feature values are estimates; please verify travel "
    "details before your trip."
)
