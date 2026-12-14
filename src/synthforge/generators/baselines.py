"""Statistical baseline tabular data generators."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from synthforge.dataset.schema import ColumnType, DatasetSchema
from synthforge.generators.base import BaseGenerator
from synthforge.transforms.transformer import _generate_identifiers


class _ColumnWiseStatisticalBaseline(BaseGenerator):
    """Shared implementation for column-wise independent statistical baselines."""

    def __init__(self, *, mode: str, seed: int = 42, device: str = "cpu") -> None:
        super().__init__(seed=seed, device="cpu")
        self.mode = mode
        self._column_models: dict[str, dict[str, Any]] = {}
        self._n_train_rows: int = 0

    def fit(
        self,
        data: pd.DataFrame,
        *,
        schema: DatasetSchema | None = None,
        val_data: pd.DataFrame | None = None,
    ) -> _ColumnWiseStatisticalBaseline:
        start = time.perf_counter()
        self.schema = schema or DatasetSchema.infer(data)
        self.schema.validate(data, strict=False)
        self._column_models = {}
        self._n_train_rows = len(data)

        for col in self.schema.column_order:
            spec = self.schema.columns[col]
            if spec.dtype == ColumnType.IDENTIFIER:
                self._column_models[col] = {
                    "kind": "identifier",
                    "strategy": spec.identifier_strategy,
                    "prefix": spec.id_prefix,
                }
                continue

            series = data[col]
            missing_rate = float(series.isna().mean())
            non_null = series.dropna()

            if spec.dtype in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
                vals = pd.to_numeric(non_null, errors="coerce").dropna().to_numpy(dtype=np.float64)
                if vals.size == 0:
                    vals = np.array([0.0], dtype=np.float64)
                mean = float(np.mean(vals))
                std = float(np.std(vals, ddof=0))
                if std <= 0.0:
                    std = 1e-6
                if self.mode == "categorical_frequency":
                    # Discretize continuous features into histogram bins for frequency baseline
                    counts, edges = np.histogram(vals, bins=min(20, max(2, vals.size // 5)))
                    probs = counts / max(1, counts.sum())
                    self._column_models[col] = {
                        "kind": "histogram",
                        "edges": edges,
                        "probs": probs,
                        "is_int": spec.dtype in {ColumnType.INTEGER, ColumnType.DISCRETE},
                        "missing_rate": missing_rate,
                    }
                else:
                    self._column_models[col] = {
                        "kind": "numeric",
                        "dtype": spec.dtype.value,
                        "values": vals,
                        "mean": mean,
                        "std": std,
                        "min": float(np.min(vals)),
                        "max": float(np.max(vals)),
                        "missing_rate": missing_rate,
                    }
            elif spec.dtype == ColumnType.DATETIME:
                parsed = pd.to_datetime(non_null, errors="coerce").dropna()
                ts = (parsed.astype("int64") / 1e9).to_numpy(dtype=np.float64)
                if ts.size == 0:
                    ts = np.array([0.0], dtype=np.float64)
                self._column_models[col] = {
                    "kind": "datetime",
                    "values": ts,
                    "mean": float(np.mean(ts)),
                    "std": max(1.0, float(np.std(ts, ddof=0))),
                    "missing_rate": missing_rate,
                }
            else:
                vals_list = non_null.tolist()
                if not vals_list:
                    vals_list = [False] if spec.dtype == ColumnType.BOOLEAN else ["__missing__"]
                unique_vals, counts = np.unique(
                    np.asarray(vals_list, dtype=object), return_counts=True
                )
                probs = counts.astype(np.float64) / counts.sum()
                self._column_models[col] = {
                    "kind": "categorical",
                    "dtype": spec.dtype.value,
                    "categories": unique_vals.tolist(),
                    "probs": probs,
                    "missing_rate": missing_rate,
                }

        duration = time.perf_counter() - start
        self.training_metadata = {
            "method": self.method_name,
            "train_rows": len(data),
            "training_duration_s": round(duration, 4),
            "privacy_warning": (
                "Statistical baselines do NOT provide privacy guarantees and may reproduce "
                "frequent attribute combinations."
            ),
        }
        self.fitted = True
        return self

    def _generate_batch(
        self,
        num_samples: int,
        *,
        rng: np.random.Generator,
        conditions: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        assert self.schema is not None
        out: dict[str, Any] = {}
        for col in self.schema.column_order:
            model = self._column_models[col]
            kind = model["kind"]
            if kind == "identifier":
                out[col] = _generate_identifiers(
                    count=num_samples,
                    strategy=model["strategy"],
                    prefix=model["prefix"],
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
                continue

            if kind == "numeric":
                if self.mode == "gaussian":
                    sampled = rng.normal(loc=model["mean"], scale=model["std"], size=num_samples)
                else:
                    # Independent marginal / empirical sampling
                    sampled = rng.choice(model["values"], size=num_samples, replace=True)
                if model["dtype"] in {ColumnType.INTEGER.value, ColumnType.DISCRETE.value}:
                    sampled = np.rint(sampled)
                series = pd.Series(sampled)
                if model["missing_rate"] > 0.0:
                    mask = rng.random(num_samples) < model["missing_rate"]
                    series = series.astype(float)
                    series[mask] = np.nan
                elif model["dtype"] in {ColumnType.INTEGER.value, ColumnType.DISCRETE.value}:
                    series = series.astype(np.int64)
                out[col] = series

            elif kind == "histogram":
                edges = model["edges"]
                probs = model["probs"]
                bin_idx = rng.choice(len(probs), size=num_samples, p=probs)
                lows = edges[bin_idx]
                highs = edges[bin_idx + 1]
                sampled = rng.uniform(lows, highs)
                if model["is_int"]:
                    sampled = np.rint(sampled).astype(np.int64)
                series = pd.Series(sampled)
                if model["missing_rate"] > 0.0:
                    mask = rng.random(num_samples) < model["missing_rate"]
                    series = series.astype(float)
                    series[mask] = np.nan
                out[col] = series

            elif kind == "datetime":
                if self.mode == "gaussian":
                    ts = rng.normal(loc=model["mean"], scale=model["std"], size=num_samples)
                else:
                    ts = rng.choice(model["values"], size=num_samples, replace=True)
                dt = pd.to_datetime(np.rint(ts), unit="s", errors="coerce")
                if model["missing_rate"] > 0.0:
                    mask = rng.random(num_samples) < model["missing_rate"]
                    dt = dt.mask(mask, pd.NaT)
                out[col] = dt

            else:
                cats = model["categories"]
                probs = model["probs"]
                idx = rng.choice(len(cats), size=num_samples, p=probs)
                vals = [cats[int(i)] for i in idx]
                series = pd.Series(vals)
                if model["dtype"] == ColumnType.BOOLEAN.value:
                    series = series.astype(bool)
                if model["missing_rate"] > 0.0:
                    mask = rng.random(num_samples) < model["missing_rate"]
                    series = series.astype(object)
                    series[mask] = np.nan
                out[col] = series

        return pd.DataFrame(out)

    def parameter_count(self) -> int:
        count = 0
        for model in self._column_models.values():
            if "values" in model:
                count += int(len(model["values"]))
            elif "probs" in model:
                count += int(len(model["probs"]))
            else:
                count += 4
        return count


class IndependentMarginalGenerator(_ColumnWiseStatisticalBaseline):
    """Sample each feature independently from its marginal empirical distribution."""

    method_name = "independent"

    def __init__(self, *, seed: int = 42, device: str = "cpu") -> None:
        super().__init__(mode="independent", seed=seed, device=device)


class EmpiricalGenerator(_ColumnWiseStatisticalBaseline):
    """Empirical distribution sampling baseline per column."""

    method_name = "empirical"

    def __init__(self, *, seed: int = 42, device: str = "cpu") -> None:
        super().__init__(mode="empirical", seed=seed, device=device)


class GaussianGenerator(_ColumnWiseStatisticalBaseline):
    """Independent Gaussian baseline for numerical columns + categorical frequency sampling."""

    method_name = "gaussian"

    def __init__(self, *, seed: int = 42, device: str = "cpu") -> None:
        super().__init__(mode="gaussian", seed=seed, device=device)


class CategoricalFrequencyGenerator(_ColumnWiseStatisticalBaseline):
    """Frequency-based baseline using categorical probabilities and binned histograms."""

    method_name = "categorical_frequency"

    def __init__(self, *, seed: int = 42, device: str = "cpu") -> None:
        super().__init__(mode="categorical_frequency", seed=seed, device=device)


class BootstrapGenerator(BaseGenerator):
    """Bootstrap resampling baseline.

    WARNING: Bootstrap resampling directly reproduces existing training records
    and MUST NOT be treated as privacy-preserving or anonymous synthetic data.
    """

    method_name = "bootstrap"
    is_bootstrap = True

    def __init__(self, *, seed: int = 42, device: str = "cpu") -> None:
        super().__init__(seed=seed, device="cpu")
        self._train_df: pd.DataFrame | None = None

    def fit(
        self,
        data: pd.DataFrame,
        *,
        schema: DatasetSchema | None = None,
        val_data: pd.DataFrame | None = None,
    ) -> BootstrapGenerator:
        start = time.perf_counter()
        self.schema = schema or DatasetSchema.infer(data)
        self.schema.validate(data, strict=False)
        self._train_df = data.reset_index(drop=True).copy()
        self.training_metadata = {
            "method": self.method_name,
            "train_rows": len(data),
            "training_duration_s": round(time.perf_counter() - start, 4),
            "warning": (
                "BootstrapGenerator resamples actual training rows with replacement and "
                "directly reproduces training records; it does not provide privacy protection."
            ),
        }
        self.fitted = True
        return self

    def _generate_batch(
        self,
        num_samples: int,
        *,
        rng: np.random.Generator,
        conditions: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        assert self._train_df is not None and self.schema is not None
        idx = rng.integers(0, len(self._train_df), size=num_samples)
        sampled = self._train_df.iloc[idx].reset_index(drop=True).copy()
        for col in self.schema.identifier_columns:
            spec = self.schema.columns[col]
            sampled[col] = _generate_identifiers(
                count=num_samples,
                strategy=spec.identifier_strategy,
                prefix=spec.id_prefix,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
        return sampled

    def parameter_count(self) -> int:
        if self._train_df is None:
            return 0
        return int(self._train_df.size)
