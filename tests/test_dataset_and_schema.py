"""Tests for dataset I/O, schema inference, profiling, and validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthforge import ColumnType, DatasetSchema, load_dataset, profile_dataset, save_dataset
from synthforge.exceptions import DataLoadingError, SchemaValidationError


def test_load_and_save_formats(tmp_path) -> None:
    df = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4],
            "amount": [10.5, 20.0, 30.5, 40.0],
            "segment": ["a", "b", "a", "c"],
        }
    )
    csv_path = save_dataset(df, tmp_path / "sample.csv")
    json_path = save_dataset(df, tmp_path / "sample.json")
    jsonl_path = save_dataset(df, tmp_path / "sample.jsonl")

    assert len(load_dataset(csv_path)) == 4
    assert len(load_dataset(json_path)) == 4
    assert len(load_dataset(jsonl_path)) == 4

    # Prevent silent overwrite
    with pytest.raises(DataLoadingError):
        save_dataset(df, csv_path, overwrite=False)

    # NumPy array loading
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    arr_df = load_dataset(arr, columns=["x", "y"])
    assert list(arr_df.columns) == ["x", "y"]
    assert arr_df.shape == (2, 2)


def test_loading_safety_limits(tmp_path) -> None:
    df = pd.DataFrame({"a": range(20), "b": range(20)})
    p = save_dataset(df, tmp_path / "big.csv")
    with pytest.raises(DataLoadingError):
        load_dataset(p, max_rows=10)
    with pytest.raises(DataLoadingError):
        load_dataset(p, max_file_bytes=5)


def test_schema_inference_mixed_types_and_identifiers() -> None:
    n = 30
    df = pd.DataFrame(
        {
            "customer_id": np.arange(100, 100 + n),
            "age": np.linspace(20, 60, n, dtype=int),
            "income": np.linspace(30000.0, 90000.0, n),
            "tier": ["basic", "pro", "enterprise"] * 10,
            "active": [True, False] * 15,
            "signup_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        }
    )
    df.loc[0, "income"] = np.nan

    schema = DatasetSchema.infer(df, target_column="tier")
    assert schema.columns["customer_id"].dtype == ColumnType.IDENTIFIER
    assert schema.columns["income"].dtype == ColumnType.CONTINUOUS
    assert schema.columns["income"].nullable is True
    assert schema.columns["tier"].dtype == ColumnType.CATEGORICAL
    assert schema.columns["active"].dtype == ColumnType.BOOLEAN
    assert schema.columns["signup_date"].dtype == ColumnType.DATETIME
    assert schema.primary_key == "customer_id"

    schema.validate(df, strict=True)

    # Corrupt data triggers SchemaValidationError
    bad_df = df.copy()
    bad_df.loc[1, "tier"] = "unseen_tier"
    with pytest.raises(SchemaValidationError):
        schema.validate(bad_df, strict=True)


def test_profile_dataset_analytics() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 100.0, 1.0],
            "y": [2.0, 4.0, 6.0, 8.0, 200.0, 2.0],
            "cat": ["a", "a", "b", "b", "c", "a"],
        }
    )
    prof = profile_dataset(df)
    assert prof["row_count"] == 6
    assert prof["duplicate_rows"] == 1
    assert prof["outliers"]["x"]["iqr_outlier_count"] >= 1
    assert pytest.approx(prof["pearson_correlation"]["x"]["y"], abs=1e-3) == 1.0
