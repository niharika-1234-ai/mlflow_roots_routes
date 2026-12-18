# Tourism dataset documentation

## Dataset source and attribution

This is a small, manually curated academic seed dataset, not a downloaded
visitor, booking, survey, or government statistical dataset. Destination names,
general types, and district associations were checked against public tourism
pages operated by the Government of Jharkhand and district administrations.
The `source_url` column links the relevant source page for each row.

Additional references used to identify destination categories and context:

- Directorate of Tourism, Government of Jharkhand, homepage:
  <https://tourism.jharkhand.gov.in/>
- Directorate of Tourism, waterfalls and dams:
  <https://tourism.jharkhand.gov.in/destinationCTDetails/2>
- Directorate of Tourism, destination details for Hundru Falls:
  <https://tourism.jharkhand.gov.in/destinationDetails/95>
- Directorate of Tourism, destination details for Dassam Falls:
  <https://tourism.jharkhand.gov.in/destinationDetails/64>
- Directorate of Tourism, destination details for Jonha Falls:
  <https://tourism.jharkhand.gov.in/destinationDetails/51>
- Latehar District, Government of Jharkhand, tourist places and Betla National
  Park: <https://latehar.nic.in/tourist-places/> and
  <https://latehar.nic.in/tourist-place/betla-national-park/>
- Ramgarh District, Government of Jharkhand, Patratu Dam:
  <https://ramgarh.nic.in/tourist-place/patratu-dam/>
- Deoghar District, Government of Jharkhand, tourist places:
  <https://deoghar.nic.in/tourist-places/>
- Giridih District, Government of Jharkhand, Parasnath:
  <https://giridih.nic.in/tourist-place/parasnath/>
- Dhanbad District, Government of Jharkhand, Maithon Dam:
  <https://dhanbad.nic.in/tourist-place/maithon-dam/>
- Jamshedpur District administration, Dalma Wildlife Sanctuary:
  <https://jamshedpur.nic.in/tourist-place/dalma-wild-life-sanctuary/>
- Government of Jharkhand overview:
  <https://www.jharkhand.gov.in/tourism>

The sources are attribution and cross-check references, not the source of the
numeric scores or budget estimates. Destination names in this file are
normalized for consistency. For example, the Ramgarh source describes Patratu
Dam and the Patratu valley scenery; `Patratu Valley` is the project display
name. The source pages can change, and their content has not been copied into
this dataset beyond short names and categorical labels.

## Fields

| Field | Type | Meaning and provenance |
|---|---|---|
| `destination_name` | string | Normalized destination/display name, based on linked tourism sources. |
| `category` | string | Broad tourism type, checked against linked government tourism descriptions and then normalized for this project. |
| `district` | string | District association checked against the linked state/district tourism pages. |
| `estimated_budget` | integer (INR) | Manually assigned illustrative per-person local/day budget estimate. Not an official fee, quote, or collected cost. Excludes travel to Jharkhand and can vary substantially. |
| `recommended_duration` | integer (days) | Manually assigned planning suggestion, not an official itinerary or measured average stay. |
| `nature_score` | numeric (0-5) | Manually assigned prototype preference score for nature-oriented interest. |
| `culture_score` | numeric (0-5) | Manually assigned prototype preference score for cultural or spiritual interest. |
| `adventure_score` | numeric (0-5) | Manually assigned prototype preference score for adventure-oriented interest. |
| `eco_score` | numeric (0-5) | Manually assigned prototype score for nature/eco-tourism suitability; not a certification or impact assessment. |
| `accessibility_score` | numeric (0-5) | Manually assigned rough access score for prototyping; not an accessibility audit or a verified transport/service rating. |
| `source_url` | URL string | Public source page used to cross-check the destination and/or its district association. Not a numeric-data source. |

Scores use a simple project-defined scale: 0 means the attribute is not a
primary reason for selecting the place in this prototype, and 5 means it is a
stronger fit. These are subjective labels for future experimentation, not
official ratings or ground truth.

## Collection method and verified versus estimated data

The 10 named places were selected for the requested project scope. A human
reviewed the linked government tourism/district pages and entered the names,
categories, and districts in the CSV. No scraping pipeline, visitor survey,
booking history, footfall series, prices feed, API, or external statistical
dataset was used.

The linked pages support destination identity and broad context; exact dataset
labels are normalized, and the links do not certify every field. The numeric
budget, duration, and five preference scores are all manually assigned
illustrative estimates. They are **not verified observations**. No visitor
statistics or official destination ratings are included.

## Preprocessing

Run `python src\preprocess.py` from the project root. The program:

1. Loads `data\tourism_dataset.csv` with Pandas and reports input missing values.
2. Trims text and treats blank text as missing.
3. Removes rows without a destination name, then drops repeated destination
   names (case-insensitive; first occurrence is retained).
4. Converts numeric columns explicitly and rejects invalid values or out of
   range preference scores.
5. Fills missing category/district values with `Unknown`. Fills missing
   numeric values with that column's median (rounded to a whole number for
   budget/duration), and errors if a numeric field has no usable values.
6. One-hot encodes `category` and `district`. Keeps `destination_name` only as
   a row identifier; `source_url` is provenance and is excluded from features.
7. Saves the numeric feature table to
   `data\processed\tourism_features.csv`.

The transformed file is only a preprocessed feature table. It is not a trained
model, model prediction, or evaluation result.

## Limitations

- Ten rows are insufficient to establish a representative catalogue or train
  and evaluate a useful general recommendation model.
- Subjective numeric fields create labels/features with human judgment and may
  encode unsupported assumptions or bias. They must be validated with local
  tourism stakeholders and replaced or supplemented with documented evidence
  before practical use.
- Budget depends on origin, season, transport, party size, accommodation, and
  fees; this seed estimate is not suitable for trip quotations.
- Duration and accessibility scores are not measured. Check current routes,
  safety notices, operating seasons, permissions, and visitor facilities with
  official sources before travel.
- A source page is a point-in-time reference; verify it and district boundaries
  before publishing or operational use.
- This dataset alone does not provide user preference or outcome labels, so it
  cannot support a genuine supervised recommendation evaluation yet.
