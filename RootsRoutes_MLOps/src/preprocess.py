"""Validate the seed tourism CSV and export an encoded feature table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "tourism_dataset.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "tourism_features.csv"

REQUIRED_COLUMNS = [
    "destination_name",
    "category",
    "district",
    "estimated_budget",
    "recommended_duration",
    "nature_score",
    "culture_score",
    "adventure_score",
    "eco_score",
    "accessibility_score",
]
CATEGORICAL_COLUMNS = ["category", "district"]
INTEGER_COLUMNS = ["estimated_budget", "recommended_duration"]
SCORE_COLUMNS = [
    "nature_score",
    "culture_score",
    "adventure_score",
    "eco_score",
    "accessibility_score",
]
NUMERIC_COLUMNS = INTEGER_COLUMNS + SCORE_COLUMNS


def load_and_preprocess(
    input_path: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load, validate, clean, and encode a tourism CSV without training a model."""
    data = pd.read_csv(input_path)
    input_rows = len(data)
    input_columns = len(data.columns)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    for column in ["destination_name", *CATEGORICAL_COLUMNS]:
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)

    missing_before = data.isna().sum().astype(int).to_dict()
    missing_names = int(data["destination_name"].isna().sum())
    data = data.dropna(subset=["destination_name"]).copy()
    data["_destination_key"] = data["destination_name"].str.casefold()
    duplicate_count = int(data.duplicated(subset=["_destination_key"]).sum())
    data = data.drop_duplicates(subset=["_destination_key"], keep="first").copy()
    data = data.drop(columns="_destination_key")

    for column in NUMERIC_COLUMNS:
        try:
            data[column] = pd.to_numeric(data[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"Column '{column}' must contain numeric values.") from error

        if data[column].isna().all():
            raise ValueError(
                f"Column '{column}' contains no usable numeric values to impute."
            )
        observed_values = data[column].dropna()
        if column in INTEGER_COLUMNS and not observed_values.mod(1).eq(0).all():
            raise ValueError(f"Column '{column}' must contain whole numbers.")
        imputation_value = data[column].median()
        if column in INTEGER_COLUMNS:
            imputation_value = round(imputation_value)
        data[column] = data[column].fillna(imputation_value)

    if (data[INTEGER_COLUMNS] <= 0).any().any():
        raise ValueError("Budget and recommended duration values must be positive.")
    if not data[SCORE_COLUMNS].ge(0).all().all() or not data[
        SCORE_COLUMNS
    ].le(5).all().all():
        raise ValueError("Preference scores must be between 0 and 5.")

    for column in CATEGORICAL_COLUMNS:
        data[column] = data[column].fillna("Unknown")

    for column in INTEGER_COLUMNS:
        if not data[column].mod(1).eq(0).all():
            raise ValueError(f"Column '{column}' must contain whole numbers.")
        data[column] = data[column].astype("int64")

    # Keep names for joining recommendations back to places, not as model inputs.
    identifiers = data[["destination_name"]].reset_index(drop=True)
    numeric_features = data[NUMERIC_COLUMNS].reset_index(drop=True)
    categorical_features = pd.get_dummies(
        data[CATEGORICAL_COLUMNS],
        columns=CATEGORICAL_COLUMNS,
        prefix=CATEGORICAL_COLUMNS,
        dtype="int64",
    ).reset_index(drop=True)
    processed = pd.concat(
        [identifiers, numeric_features, categorical_features],
        axis=1,
    )

    summary: dict[str, object] = {
        "input_rows": int(input_rows),
        "output_rows": int(len(data)),
        "input_columns": int(input_columns),
        "missing_values_before": missing_before,
        "missing_destination_names_removed": missing_names,
        "duplicate_destinations_removed": duplicate_count,
        "output_columns": int(len(processed.columns)),
    }
    return processed, summary


def preprocess_dataset(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, object]:
    """Write the encoded feature CSV and return a summary for the CLI or tests."""
    processed, summary = load_and_preprocess(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False)
    summary["output_path"] = str(output_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate tourism data and create encoded model-ready features."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Input tourism CSV (defaults to data/tourism_dataset.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output feature CSV (defaults to data/processed/tourism_features.csv).",
    )
    arguments = parser.parse_args()

    summary = preprocess_dataset(arguments.input, arguments.output)
    print(f"Input rows: {summary['input_rows']}")
    print(f"Input columns: {summary['input_columns']}")
    print("Missing values before preprocessing:")
    print(pd.Series(summary["missing_values_before"]).to_string())
    print(
        "Rows removed for missing destination names: "
        f"{summary['missing_destination_names_removed']}"
    )
    print(
        "Duplicate destinations removed: "
        f"{summary['duplicate_destinations_removed']}"
    )
    print(f"Processed rows: {summary['output_rows']}")
    print(f"Processed columns: {summary['output_columns']}")
    print(f"Processed feature table saved to: {summary['output_path']}")


if __name__ == "__main__":
    main()
