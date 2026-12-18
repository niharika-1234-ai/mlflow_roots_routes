# Phase 3: content-based recommendation model

## Summary

This phase fits a content-based destination recommender with scikit-learn's
`NearestNeighbors(metric="cosine")`. It uses the Phase 2 CSV and calls its
`load_and_preprocess` function. It does not create user/history labels, train a
supervised classifier, create a frontend, or start a Flask API.

The current catalogue contains only 10 destinations. Its budget, duration, and
destination preference scores are manually assigned estimates documented in
[`../data/DATASET_DOCUMENTATION.md`](../data/DATASET_DOCUMENTATION.md). They are
not official ratings, measured prices, or visitor outcomes. Consequently,
recommendations demonstrate the pipeline, not validated real-world quality.

## Why nearest neighbors and cosine similarity

Nearest neighbors is a simple, inspectable content-based baseline: every
destination is represented by the same numeric fields as the user's profile,
and the fitted index finds destinations with the most similar vectors. Cosine
similarity compares the angle between two vectors rather than their raw
magnitude. `NearestNeighbors` returns cosine distances (`1 - similarity`); the
prediction module converts these to bounded similarity scores for display.

All model input values are non-negative. Budget and duration are transformed
with a `MaxAbsScaler` fitted on destination data; the five preference/fit
scores are divided by their documented maximum of 5. The same fitted scaler and
score scaling are used for destination rows and user profiles, keeping budget
and duration from overwhelming the five 0-5 score dimensions simply because
they have larger numeric units. Scaled budget and duration are capped at 1 for
out-of-catalogue user inputs, so unusually large values cannot dominate the
cosine calculation.

Category and district are one-hot encoded by Phase 2 preprocessing. They are
retained for display but are not similarity inputs because the current user
profile does not ask for a preferred category or district.

## Inputs and outputs

The prediction function accepts a mapping with exactly these numeric fields:

| Input | Meaning |
|---|---|
| `budget` | Maximum illustrative local/day budget in INR. Destinations with `estimated_budget` above this amount are excluded. |
| `duration` | Preferred duration in days; compared as a content feature, not a hard stay-length filter. |
| `nature_preference` | Nature interest, 0-5. |
| `culture_preference` | Culture interest, 0-5. |
| `adventure_preference` | Adventure interest, 0-5. |
| `eco_preference` | Eco-tourism interest, 0-5. |
| `accessibility_preference` | Desired accessibility, 0-5. |

`recommend_destinations(..., top_k=3)` returns up to `top_k` affordable results,
ordered by decreasing similarity. Each result includes rank, destination name,
district, category, estimated budget, recommended duration, and cosine
similarity score (0-1). The function raises a clear `ValueError` for invalid
inputs and `NoRecommendationsError` if the budget excludes every destination.

## Training, persistence, and loading

From the project root, run:

```cmd
python -m src.train
```

Training validates and transforms the CSV through Phase 2 preprocessing, fits
the scaler and cosine nearest-neighbor index, and saves:

- `models\tourism_recommender.joblib` — fitted index, scaler, and destination
  records bundled together.
- `models\model_config.json` — algorithm/feature settings, model version,
  scikit-learn version, destination count, preprocessing summary, and source
  CSV SHA-256 for reproducibility.

Use the prediction module after training:

```cmd
python -m src.predict --budget 3000 --duration 2 --nature 5 --culture 1 --adventure 3 --eco 5 --accessibility 3 --top-k 3
```

Python callers may use `load_model()` once and pass the result to repeated
`recommend_destinations()` calls. The default CLI loads the saved local model.
Only load Joblib artifacts that you trust.

## Evaluation and limitations

`tests/test_dataset.py` and `tests/test_model.py` check dataset validation,
model save/load, recommendation count and schema, ranking, similarity bounds,
affordability, feature scaling, and invalid inputs. The combined run completed
with **20 passed in 4.48 seconds**. Passing these tests is **functional
verification**, not evidence of recommendation quality.

A CLI smoke test with budget 3000 INR, duration 2 days, and profile scores
`(nature=5, culture=1, adventure=3, eco=5, accessibility=3)` returned three
affordable destinations: Betla National Park, Netarhat, and Dalma Wildlife
Sanctuary, in descending cosine similarity. This is one run against the
manually scored seed data, not a relevance judgment or quality evaluation.

No accuracy, precision, recall, hit rate, or NDCG is claimed: there is no
ground-truth user preference, booking, or relevance dataset. Recommendation
quality should be assessed later with a documented, independently collected
relevance set. Suitable measures include:

- **Catalog coverage:** unique destinations recommended across a defined set
  of user profiles, divided by the available catalogue size.
- **Intra-list diversity:** one minus the mean pairwise similarity between
  items in each recommendation list, using a documented item representation.
- **Ranking relevance:** NDCG@k or Precision@k only after obtaining defensible
  user relevance labels or judgments.

These quality measures have not been computed for this prototype. The 10-row
catalogue and manually assigned features are too small and subjective for
credible generalization claims. Estimated budgets are not quotations;
duration and accessibility estimates are not verified; the budget filter uses
those estimates as-is. Refresh source data and consult local tourism
stakeholders before real-world use. The Phase 5 Flask REST API loads this
saved model without retraining it; see [`flask_api.md`](flask_api.md). No
frontend or website integration is included.
