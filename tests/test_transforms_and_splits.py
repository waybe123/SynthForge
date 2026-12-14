"""Tests for reversible transformations, dataset splitting, and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthforge import DatasetSchema, DataTransformer, split_dataset
from synthforge.dataset.split import assert_no_exact_row_leakage


@pytest.mark.parametrize("scaler", ["standard", "minmax", "quantile"])
@pytest.mark.parametrize("cat_enc", ["onehot", "ordinal"])
def test_reversible_mixed_type_transformations(scaler: str, cat_enc: str) -> None:
    n = 40
    df = pd.DataFrame(
        {
            "row_id": [f"id_{i}" for i in range(n)],
            "num": np.linspace(10.0, 50.0, n),
            "count": np.arange(n) % 7,
            "cat": ["red", "green", "blue", "red"] * 10,
            "flag": [True, False] * 20,
            "created_at": pd.date_range("2025-01-01", periods=n, freq="D"),
        }
    )
    df.loc[3, "num"] = np.nan
    df.loc[7, "cat"] = np.nan

    schema = DatasetSchema.infer(df, identifier_columns=["row_id"])
    tf = DataTransformer(
        numeric_scaler=scaler,
        categorical_encoding=cat_enc,
        add_missing_indicators=True,
        seed=42,
    )
    mat = tf.fit_transform(df, schema=schema)
    assert mat.dtype == np.float32
    assert mat.shape[0] == n
    assert not np.isnan(mat).any()

    reconstructed = tf.inverse_transform(mat, seed=42)
    assert list(reconstructed.columns) == list(df.columns)
    assert reconstructed["row_id"].nunique() == n
    assert pd.isna(reconstructed.loc[3, "num"])
    assert pd.isna(reconstructed.loc[7, "cat"])
    assert np.allclose(
        reconstructed["num"].dropna().to_numpy(float),
        df["num"].dropna().to_numpy(float),
        atol=0.5,
    )
    assert (reconstructed["cat"].dropna().astype(str) == df["cat"].dropna().astype(str)).all()
    assert (reconstructed["flag"].astype(bool) == df["flag"].astype(bool)).all()


def test_transformer_json_roundtrip() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": ["x", "y", "x", "z"]})
    tf = DataTransformer(numeric_scaler="quantile")
    m1 = tf.fit_transform(df)
    payload = tf.to_dict()
    tf2 = DataTransformer.from_dict(payload)
    m2 = tf2.transform(df)
    assert np.allclose(m1, m2, atol=1e-5)


def test_dataset_splits_and_no_leakage() -> None:
    n = 100
    df = pd.DataFrame(
        {
            "entity": np.repeat(np.arange(20), 5),
            "ts": pd.date_range("2024-01-01", periods=n, freq="h"),
            "x": np.linspace(0.0, 99.0, n),
            "target": ([0, 1] * 50),
        }
    )

    s_rand = split_dataset(df, strategy="random", seed=7)
    s_rand.validate_no_leakage()
    assert len(s_rand.train) + len(s_rand.val) + len(s_rand.test) == n

    s_strat = split_dataset(df, strategy="stratified", stratify_column="target", seed=7)
    s_strat.validate_no_leakage()
    assert abs(s_strat.train["target"].mean() - 0.5) < 0.05

    s_grp = split_dataset(df, strategy="group", group_column="entity", seed=7)
    s_grp.validate_no_leakage(id_column="entity")
    assert len(set(s_grp.train["entity"]) & set(s_grp.test["entity"])) == 0

    s_time = split_dataset(df, strategy="chronological", time_column="ts")
    assert s_time.train["ts"].max() < s_time.val["ts"].min()
    assert s_time.val["ts"].max() < s_time.test["ts"].min()
    assert assert_no_exact_row_leakage(s_time.train, s_time.test) == 0.0
