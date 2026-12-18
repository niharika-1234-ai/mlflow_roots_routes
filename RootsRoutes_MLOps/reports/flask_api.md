# Phase 5: Flask REST API

## What this API does

A REST API lets another program send an HTTP request and receive a structured
response, usually JSON. Flask is used because it is a small Python web
framework that makes it straightforward to define the required GET and POST
routes.

This is a backend API only. It does not create a frontend or connect to the
original Roots & Routes website.

## How it uses the model

When `app.py` starts, `create_app()` calls the existing
`src.predict.load_model()` once and stores the loaded Joblib bundle in Flask's
application configuration. Each `/predict` request calls the existing
`recommend_destinations()` function with that loaded bundle. The API does not
retrain the model, reload it for every request, or implement another
recommendation formula.

If either saved model file is missing or invalid, the error is logged by the
server. `/health` reports the service as unhealthy and `/predict` returns
HTTP 503 with a short message; no Python traceback is returned to the caller.

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /` | API name, official project title, readiness status, and endpoint list. |
| `GET /health` | API health, model-loaded flag, and model version. Returns 503 if the model could not be loaded. |
| `POST /predict` | Validates a JSON profile and returns up to `top_k` recommendations. |

The current model has 10 indexed destinations. `top_k` must be a positive
integer no greater than the number of indexed destinations. A valid request
can return fewer than `top_k` results if fewer destinations fit the budget.

## Prediction request

Send `Content-Type: application/json` with all fields:

```json
{
  "budget": 3000,
  "duration": 2,
  "nature": 5,
  "culture": 1,
  "adventure": 3,
  "eco": 5,
  "accessibility": 3,
  "top_k": 3
}
```

Budget and duration must be finite positive numbers. The five preference
scores must be finite numbers from 0 to 5. `top_k` must be an integer from 1
through 10 for the current model. JSON booleans and numeric strings are not
accepted as numeric input.

## Successful response example

This response was returned by the saved model for the request above (HTTP
200). Similarity scores are model outputs, not accuracy or quality metrics.

```json
{
  "count": 3,
  "model_version": "1.0.0",
  "recommendations": [
    {
      "category": "Wildlife",
      "destination_name": "Betla National Park",
      "district": "Latehar",
      "estimated_budget": 3000,
      "recommendation_rank": 1,
      "recommended_duration": 2,
      "similarity_score": 0.991701
    },
    {
      "category": "Scenic",
      "destination_name": "Netarhat",
      "district": "Latehar",
      "estimated_budget": 2500,
      "recommendation_rank": 2,
      "recommended_duration": 2,
      "similarity_score": 0.990418
    },
    {
      "category": "Wildlife",
      "destination_name": "Dalma Wildlife Sanctuary",
      "district": "East Singhbhum",
      "estimated_budget": 2200,
      "recommendation_rank": 3,
      "recommended_duration": 2,
      "similarity_score": 0.990227
    }
  ]
}
```

## Errors and HTTP status codes

All API errors use a JSON object with an `error` field. Examples:

**Missing fields — HTTP 400**

```json
{
  "error": "Invalid request fields (missing fields: accessibility, adventure, culture, duration, eco, nature, top_k)."
}
```

**Malformed JSON — HTTP 400**

```json
{
  "error": "Request body must contain valid JSON."
}
```

**Invalid preference value — HTTP 422**

```json
{
  "error": "'nature' must be between 0 and 5."
}
```

**Wrong content type — HTTP 415**

```json
{
  "error": "Content-Type must be application/json."
}
```

**Model unavailable — HTTP 503**

```json
{
  "error": "The trained model is unavailable. Check the model files in models/."
}
```

Unexpected server errors are logged on the server and returned as a generic
HTTP 500 JSON message without exposing a traceback.

## Run the API on Windows

From the project directory in Command Prompt, activate the environment and
start Flask:

```cmd
venv\Scripts\activate.bat
python app.py
```

The local API is available at <http://127.0.0.1:5001>. The MLflow dashboard
uses port 5000, so the API uses port 5001 to avoid a port conflict. Keep the
server window open while making requests.

Run all project tests from another terminal in the project directory:

```cmd
python -m pytest -q tests
```

## Test with PowerShell

In PowerShell, check the service and model status:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5001/"
Invoke-RestMethod -Uri "http://127.0.0.1:5001/health"
```

Send a recommendation request:

```powershell
$body = @{
    budget = 3000
    duration = 2
    nature = 5
    culture = 1
    adventure = 3
    eco = 5
    accessibility = 3
    top_k = 3
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:5001/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

## Test with Postman

1. Start the server with `python app.py`.
2. Send `GET http://127.0.0.1:5001/` and
   `GET http://127.0.0.1:5001/health`.
3. Create a `POST` request to `http://127.0.0.1:5001/predict`.
4. Choose **Body → raw → JSON**, paste the request example above, and send it.
5. To test validation, remove a required field, use an out-of-range score, or
   set `top_k` to 11. The API responds with a JSON error and the corresponding
   client-error status.

The Flask tests use the test client and the saved local model; they do not
start a public server or retrain the recommender.
