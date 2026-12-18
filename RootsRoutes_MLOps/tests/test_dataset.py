from pathlib import Path

import pandas as pd
import pytest

from src.preprocess import (
    DEFAULT_INPUT_PATH,
    REQUIRED_COLUMNS,
    load_and_preprocess,
    preprocess_dataset,
)


def test_seed_dataset_has_expected_schema_and_valid_values() -> None:
    data = pd.read_csv(DEFAULT_INPUT_PATH)

    assert set(REQUIRED_COLUMNS).issubset(data.columns)
    assert len(data) == 10
    assert data["destination_name"].is_unique
    assert data[REQUIRED_COLUMNS].notna().all().all()
    assert data["estimated_budget"].gt(0).all()
    assert data["recommended_duration"].gt(0).all()
    assert data[
        [
            "nature_score",
            "culture_score",
            "adventure_score",
            "eco_score",
            "accessibility_score",
        ]
    ].apply(lambda column: column.between(0, 5).all()).all()
    assert data["source_url"].str.startswith("https://").all()


def test_preprocessing_encodes_categories_and_writes_csv(tmp_path: Path) -> None:
    output_path = tmp_path / "processed" / "features.csv"

    summary = preprocess_dataset(DEFAULT_INPUT_PATH, output_path)
    processed = pd.read_csv(output_path)

    assert summary["input_rows"] == 10
    assert summary["output_rows"] == 10
    assert summary["duplicate_destinations_removed"] == 0
    assert "category_Waterfall" in processed.columns
    assert "district_Ranchi" in processed.columns
    assert "source_url" not in processed.columns
    assert processed.select_dtypes(include="number").notna().all().all()


def test_preprocessing_imputes_missing_values_and_removes_duplicates(
    tmp_path: Path,
) -> None:
    data = pd.read_csv(DEFAULT_INPUT_PATH).iloc[:3].copy()
    duplicate = data.iloc[[0]].copy()
    duplicate.loc[:, "destination_name"] = "  " + duplicate["destination_name"] + "  "
    missing_name = data.iloc[[0]].copy()
    missing_name.loc[:, "destination_name"] = " "
    data = pd.concat([data, duplicate, missing_name], ignore_index=True)
    data.loc[0, "estimated_budget"] = 1000
    data.loc[1, "estimated_budget"] = 1001
    data.loc[2, "estimated_budget"] = float("nan")
    data.loc[2, "district"] = None
    input_path = tmp_path / "input.csv"
    data.to_csv(input_path, index=False)

    processed, summary = load_and_preprocess(input_path)

    assert summary["duplicate_destinations_removed"] == 1
    assert summary["missing_destination_names_removed"] == 1
    assert summary["output_rows"] == 3
    assert processed["estimated_budget"].notna().all()
    assert processed.loc[2, "estimated_budget"] == 1000
    assert "district_Unknown" in processed.columns


def test_preprocessing_rejects_scores_outside_documented_scale(
    tmp_path: Path,
) -> None:
    data = pd.read_csv(DEFAULT_INPUT_PATH)
    data.loc[0, "nature_score"] = 6
    input_path = tmp_path / "invalid.csv"
    data.to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="between 0 and 5"):
        load_and_preprocess(input_path)
