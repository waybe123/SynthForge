"""Tests for conditional sampling and configurable data constraint validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthforge import (
    ConditionalSampler,
    ConstraintValidator,
    GaussianCopulaGenerator,
    VAEGenerator,
)
from synthforge.exceptions import ConditionalSamplingError, ConstraintViolationError


def _make_cond_df(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    cls = rng.choice(["A", "B", "C"], size=n, p=[0.6, 0.3, 0.1])
    x = rng.normal(0.0, 1.0, size=n) + np.where(cls == "A", 3.0, 0.0)
    return pd.DataFrame({"cls": cls, "x": x})


def test_conditional_native_cvae_and_rejection_fallback() -> None:
    df = _make_cond_df()

    # Native CVAE conditioning
    cvae = VAEGenerator(
        latent_dim=8, hidden_dims=(32, 16), epochs=12, conditional_columns=["cls"], device="cpu", seed=42
    )
    cvae.fit(df)
    sampler_native = ConditionalSampler(cvae, df)
    res_native = sampler_native.sample(100, conditions={"cls": "A"}, seed=42)
    assert res_native.mechanism == "native_neural_conditioning"
    assert (res_native.data["cls"] == "A").all()

    balanced = sampler_native.sample_balanced("cls", 90, seed=42)
    counts = balanced["cls"].value_counts().to_dict()
    assert counts == {"A": 30, "B": 30, "C": 30}

    # Unconditional Copula -> rejection sampling fallback
    copula = GaussianCopulaGenerator(seed=42).fit(df)
    sampler_rej = ConditionalSampler(copula, df)
    res_rej = sampler_rej.sample(40, conditions={"cls": "C"}, seed=42)
    assert res_rej.mechanism == "rejection_sampling_fallback"
    assert (res_rej.data["cls"] == "C").all()

    # Impossible / unseen category must raise ConditionalSamplingError
    with pytest.raises(ConditionalSamplingError):
        sampler_native.sample(10, conditions={"cls": "NON_EXISTENT"})


def test_constraints_validation_rejection_and_repair() -> None:
    df = pd.DataFrame(
        {
            "rec_id": [1, 1, 3, 4],
            "qty": [-2.5, 3.7, 5.0, 101.0],
            "cat": ["ok", "bad_cat", "ok", "vip"],
            "tier": ["standard", "standard", "vip", "vip"],
            "discount": [5.0, 10.0, 60.0, 10.0],
            "start_date": pd.to_datetime(["2025-01-10", "2025-01-10", "2025-01-05", "2025-01-01"]),
            "end_date": pd.to_datetime(["2025-01-08", "2025-01-12", "2025-01-10", "2025-01-02"]),
            "low_val": [10.0, 30.0, 5.0, 8.0],
            "high_val": [20.0, 20.0, 15.0, 12.0],
        }
    )

    cv = (
        ConstraintValidator()
        .add_unique("rec_id")
        .add_non_negative("qty")
        .add_max("qty", 50.0)
        .add_integer_only("qty")
        .add_allowed_values("cat", ["ok", "vip"])
        .add_date_order("start_date", "end_date")
        .add_cross_column("low_val", "<=", "high_val")
        .add_dependency("tier", "vip", "discount", min_value=20.0)
    )

    rep = cv.validate(df)
    assert rep.invalid_rows == 3
    assert rep.valid_rows == 1
    assert rep.violation_rate == 0.75

    with pytest.raises(ConstraintViolationError):
        cv.validate(df, raise_on_violation=True)

    repaired, impact = cv.repair(df)
    rep_after = cv.validate(repaired)
    assert rep_after.invalid_rows == 0
    assert impact["rows_modified"] == 3
    assert "numeric_distribution_shifts" in impact

    # Rejection sampling helper
    rng = np.random.default_rng(5)
    cv_simple = ConstraintValidator().add_non_negative("x").add_max("x", 10.0)

    def _sampler(n: int) -> pd.DataFrame:
        return pd.DataFrame({"x": rng.uniform(-5.0, 15.0, size=n)})

    valid_df, stats = cv_simple.rejection_sample(_sampler, 50)
    assert len(valid_df) == 50
    assert cv_simple.validate(valid_df).invalid_rows == 0
    assert 0.0 < stats["acceptance_rate"] <= 1.0
