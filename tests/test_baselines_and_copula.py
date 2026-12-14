"""Tests for statistical baselines and Gaussian Copula mathematical correctness."""

from __future__ import annotations

import numpy as np
import pandas as pd

from synthforge import (
    BootstrapGenerator,
    CategoricalFrequencyGenerator,
    EmpiricalGenerator,
    GaussianCopulaGenerator,
    GaussianGenerator,
    IndependentMarginalGenerator,
)
from synthforge.generators.copula import _nearest_positive_definite


def test_statistical_baselines_execution() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "rec_id": np.arange(1, 201),
            "x": rng.normal(10.0, 2.0, size=200),
            "k": rng.integers(1, 6, size=200),
            "cat": rng.choice(["a", "b", "c"], size=200, p=[0.6, 0.3, 0.1]),
        }
    )

    for cls in [
        IndependentMarginalGenerator,
        EmpiricalGenerator,
        GaussianGenerator,
        CategoricalFrequencyGenerator,
        BootstrapGenerator,
    ]:
        gen = cls(seed=11)
        gen.fit(df)
        syn = gen.generate(300, seed=11)
        assert len(syn) == 300
        assert list(syn.columns) == list(df.columns)
        assert syn["rec_id"].nunique() == 300
        assert abs(syn["x"].mean() - df["x"].mean()) < 0.7


def test_nearest_psd_projection() -> None:
    # Indefinite symmetric matrix with negative eigenvalue
    bad = np.array([[1.0, 0.95, 0.95], [0.95, 1.0, -0.9], [0.95, -0.9, 1.0]])
    assert np.min(np.linalg.eigvalsh(bad)) < 0.0
    fixed = _nearest_positive_definite(bad)
    eigvals = np.linalg.eigvalsh(fixed)
    assert np.min(eigvals) > 0.0
    assert np.allclose(np.diag(fixed), 1.0)


def test_gaussian_copula_preserves_handcrafted_correlation() -> None:
    # Small controlled correlated dataset with known positive & negative correlations
    rng = np.random.default_rng(42)
    z = rng.normal(0.0, 1.0, size=1000)
    x1 = 10.0 + 2.0 * z
    x2 = 5.0 + 3.0 * (0.9 * z + np.sqrt(1 - 0.9**2) * rng.normal(0, 1, size=1000))
    x3 = -0.8 * x1 + rng.normal(0.0, 0.5, size=1000)
    cat = np.where(x1 > 10.0, "high", "low")
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "cat": cat})

    copula = GaussianCopulaGenerator(shrinkage=0.01, seed=42)
    copula.fit(df)
    syn = copula.generate(2000, seed=42)

    r_corr = df[["x1", "x2", "x3"]].corr().to_numpy()
    s_corr = syn[["x1", "x2", "x3"]].corr().to_numpy()
    assert np.max(np.abs(r_corr - s_corr)) < 0.08
    # Verify deterministic reproducibility with same seed
    syn2 = copula.generate(2000, seed=42)
    assert syn.equals(syn2)
