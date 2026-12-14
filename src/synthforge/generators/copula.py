"""Gaussian Copula tabular data generator implemented from scratch."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from synthforge.dataset.schema import ColumnType, DatasetSchema
from synthforge.generators.base import BaseGenerator
from synthforge.transforms.transformer import _generate_identifiers


def _nearest_positive_definite(matrix: np.ndarray, min_eigenvalue: float = 1e-6) -> np.ndarray:
    """Project a symmetric correlation matrix onto the positive definite cone."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, min_eigenvalue)
    psd = (eigvecs * clipped) @ eigvecs.T
    # Rescale back to a valid correlation matrix with unit diagonal
    diag = np.sqrt(np.maximum(np.diag(psd), min_eigenvalue))
    corr = psd / np.outer(diag, diag)
    np.fill_diagonal(corr, 1.0)
    return 0.5 * (corr + corr.T)


class GaussianCopulaGenerator(BaseGenerator):
    """Gaussian Copula generator for mixed-type tabular data.

    Algorithm:
    1. Fit marginal empirical distributions per non-identifier column.
    2. Map observations to uniform space u_j = F_j(x_j) via Probability Integral Transform
       (with smooth randomized tie-breaking for discrete/categorical variables).
    3. Map uniform variates to standard normal latent space z_j = Phi^{-1}(u_j).
    4. Estimate the latent correlation matrix with shrinkage and PSD projection.
    5. Sample Z ~ N(0, Sigma) via Cholesky decomposition.
    6. Apply inverse normal CDF U = Phi(Z) and invert each marginal distribution.
    """

    method_name = "copula"

    def __init__(
        self,
        *,
        shrinkage: float = 0.02,
        min_eigenvalue: float = 1e-6,
        eps: float = 1e-5,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        super().__init__(seed=seed, device="cpu")
        self.shrinkage = float(np.clip(shrinkage, 0.0, 0.99))
        self.min_eigenvalue = min_eigenvalue
        self.eps = eps

        self._feature_columns: list[str] = []
        self._marginals: dict[str, dict[str, Any]] = {}
        self._corr_matrix: np.ndarray | None = None
        self._cholesky: np.ndarray | None = None

    def fit(
        self,
        data: pd.DataFrame,
        *,
        schema: DatasetSchema | None = None,
        val_data: pd.DataFrame | None = None,
    ) -> GaussianCopulaGenerator:
        start = time.perf_counter()
        self.schema = schema or DatasetSchema.infer(data)
        self.schema.validate(data, strict=False)

        rng = np.random.default_rng(self.seed)
        n_rows = len(data)
        self._feature_columns = [
            col
            for col in self.schema.column_order
            if self.schema.columns[col].dtype != ColumnType.IDENTIFIER
        ]
        self._marginals = {}
        latent_cols: list[np.ndarray] = []

        for col in self._feature_columns:
            spec = self.schema.columns[col]
            series = data[col]
            missing_rate = float(series.isna().mean())
            is_missing = series.isna().to_numpy()
            non_null = series.dropna()

            if spec.dtype in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
                raw = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
                valid = raw[~np.isnan(raw)]
                if valid.size == 0:
                    valid = np.array([0.0], dtype=np.float64)
                sorted_vals = np.sort(valid)
                fill_val = float(np.median(sorted_vals))
                filled = np.where(np.isnan(raw), fill_val, raw)

                # Empirical CDF ranks with tiny tie-breaking jitter for discrete values
                u = self._empirical_pit(filled, sorted_vals, rng=rng)
                z = stats.norm.ppf(np.clip(u, self.eps, 1.0 - self.eps))
                self._marginals[col] = {
                    "kind": "numeric",
                    "dtype": spec.dtype.value,
                    "sorted_values": sorted_vals,
                    "missing_rate": missing_rate,
                }
                latent_cols.append(z)

            elif spec.dtype == ColumnType.DATETIME:
                parsed = pd.to_datetime(series, errors="coerce")
                ts = np.where(parsed.notna(), parsed.astype("int64") / 1e9, np.nan)
                valid_ts = ts[~np.isnan(ts)]
                if valid_ts.size == 0:
                    valid_ts = np.array([0.0], dtype=np.float64)
                sorted_ts = np.sort(valid_ts)
                med_ts = float(np.median(sorted_ts))
                filled = np.where(np.isnan(ts), med_ts, ts)
                u = self._empirical_pit(filled, sorted_ts, rng=rng)
                z = stats.norm.ppf(np.clip(u, self.eps, 1.0 - self.eps))
                self._marginals[col] = {
                    "kind": "datetime",
                    "sorted_values": sorted_ts,
                    "missing_rate": missing_rate,
                }
                latent_cols.append(z)

            else:
                # Categorical / Boolean ordered by empirical cumulative probability intervals
                non_null_vals = non_null.tolist()
                if not non_null_vals:
                    non_null_vals = [False] if spec.dtype == ColumnType.BOOLEAN else ["__missing__"]
                vc = pd.Series(non_null_vals).value_counts(normalize=True)
                categories = vc.index.tolist()
                probs = vc.to_numpy(dtype=np.float64)
                cum_high = np.cumsum(probs)
                cum_low = np.concatenate([[0.0], cum_high[:-1]])
                cat_bounds = {
                    cat: (float(cum_low[i]), float(cum_high[i]))
                    for i, cat in enumerate(categories)
                }

                mode_cat = categories[0]
                filled_vals = [
                    mode_cat if is_missing[i] else series.iloc[i] for i in range(n_rows)
                ]
                u = np.empty(n_rows, dtype=np.float64)
                for i, val in enumerate(filled_vals):
                    lo, hi = cat_bounds.get(val, (0.0, probs[0]))
                    u[i] = rng.uniform(lo + 1e-8, max(lo + 2e-8, hi - 1e-8))
                z = stats.norm.ppf(np.clip(u, self.eps, 1.0 - self.eps))
                self._marginals[col] = {
                    "kind": "categorical",
                    "dtype": spec.dtype.value,
                    "categories": categories,
                    "cum_high": cum_high,
                    "missing_rate": missing_rate,
                }
                latent_cols.append(z)

        if latent_cols:
            z_matrix = np.column_stack(latent_cols)
            if z_matrix.shape[1] == 1:
                corr = np.array([[1.0]], dtype=np.float64)
            else:
                raw_corr = np.corrcoef(z_matrix, rowvar=False)
                raw_corr = np.nan_to_num(raw_corr, nan=0.0, posinf=0.0, neginf=0.0)
                shrunk = (1.0 - self.shrinkage) * raw_corr + self.shrinkage * np.eye(
                    z_matrix.shape[1]
                )
                corr = _nearest_positive_definite(shrunk, min_eigenvalue=self.min_eigenvalue)
            self._corr_matrix = corr
            self._cholesky = np.linalg.cholesky(corr)
        else:
            self._corr_matrix = np.zeros((0, 0), dtype=np.float64)
            self._cholesky = np.zeros((0, 0), dtype=np.float64)

        duration = time.perf_counter() - start
        self.training_metadata = {
            "method": self.method_name,
            "train_rows": n_rows,
            "feature_columns": len(self._feature_columns),
            "shrinkage": self.shrinkage,
            "training_duration_s": round(duration, 4),
        }
        self.fitted = True
        return self

    def _empirical_pit(
        self,
        values: np.ndarray,
        sorted_ref: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Map values into (0, 1) via empirical CDF with randomized tie-breaking."""
        n = sorted_ref.size
        left = np.searchsorted(sorted_ref, values, side="left")
        right = np.searchsorted(sorted_ref, values, side="right")
        # Randomized rank between left and right breaks discrete ties smoothly
        ranks = left + rng.random(values.shape[0]) * np.maximum(1, right - left)
        return np.clip((ranks + 0.5) / (n + 1.0), self.eps, 1.0 - self.eps)

    def _inverse_empirical(self, u: np.ndarray, sorted_ref: np.ndarray) -> np.ndarray:
        """Invert uniform samples back to data scale via linear quantile interpolation."""
        n = sorted_ref.size
        if n == 1:
            return np.full(u.shape[0], sorted_ref[0], dtype=np.float64)
        grid = (np.arange(n, dtype=np.float64) + 0.5) / (n + 1.0)
        return np.interp(u, grid, sorted_ref)

    def _generate_batch(
        self,
        num_samples: int,
        *,
        rng: np.random.Generator,
        conditions: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        assert self.schema is not None and self._cholesky is not None
        dim = len(self._feature_columns)
        if dim > 0:
            eps_mat = rng.standard_normal(size=(num_samples, dim))
            z_syn = eps_mat @ self._cholesky.T
            u_syn = np.clip(stats.norm.cdf(z_syn), self.eps, 1.0 - self.eps)
        else:
            u_syn = np.zeros((num_samples, 0), dtype=np.float64)

        reconstructed: dict[str, Any] = {}
        for j, col in enumerate(self._feature_columns):
            marg = self._marginals[col]
            u_col = u_syn[:, j]
            kind = marg["kind"]

            if kind == "numeric":
                vals = self._inverse_empirical(u_col, marg["sorted_values"])
                if marg["dtype"] in {ColumnType.INTEGER.value, ColumnType.DISCRETE.value}:
                    vals = np.rint(vals)
                series = pd.Series(vals)
                if marg["missing_rate"] > 0.0:
                    mask = rng.random(num_samples) < marg["missing_rate"]
                    series = series.astype(float)
                    series[mask] = np.nan
                elif marg["dtype"] in {ColumnType.INTEGER.value, ColumnType.DISCRETE.value}:
                    series = series.astype(np.int64)
                reconstructed[col] = series

            elif kind == "datetime":
                ts = self._inverse_empirical(u_col, marg["sorted_values"])
                dt = pd.to_datetime(np.rint(ts), unit="s", errors="coerce")
                if marg["missing_rate"] > 0.0:
                    mask = rng.random(num_samples) < marg["missing_rate"]
                    dt = dt.mask(mask, pd.NaT)
                reconstructed[col] = dt

            else:
                cum_high = marg["cum_high"]
                cats = marg["categories"]
                idx = np.clip(np.searchsorted(cum_high, u_col, side="right"), 0, len(cats) - 1)
                vals = [cats[int(i)] for i in idx]
                series = pd.Series(vals)
                if marg["dtype"] == ColumnType.BOOLEAN.value:
                    series = series.astype(bool)
                if marg["missing_rate"] > 0.0:
                    mask = rng.random(num_samples) < marg["missing_rate"]
                    series = series.astype(object)
                    series[mask] = np.nan
                reconstructed[col] = series

        for col in self.schema.identifier_columns:
            spec = self.schema.columns[col]
            reconstructed[col] = _generate_identifiers(
                count=num_samples,
                strategy=spec.identifier_strategy,
                prefix=spec.id_prefix,
                seed=int(rng.integers(0, 2**31 - 1)),
            )

        return pd.DataFrame({col: reconstructed[col] for col in self.schema.column_order})

    @property
    def correlation_matrix(self) -> np.ndarray | None:
        return None if self._corr_matrix is None else self._corr_matrix.copy()

    def parameter_count(self) -> int:
        corr_params = int(self._corr_matrix.size) if self._corr_matrix is not None else 0
        marg_params = sum(
            len(m.get("sorted_values", m.get("categories", []))) for m in self._marginals.values()
        )
        return corr_params + marg_params

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "shrinkage": self.shrinkage,
                "min_eigenvalue": self.min_eigenvalue,
                "eps": self.eps,
            }
        )
        return cfg

    def export_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Export parameters as JSON-safe metadata + NumPy arrays for safe serialization."""
        arrays: dict[str, np.ndarray] = {}
        if self._corr_matrix is not None:
            arrays["corr_matrix"] = self._corr_matrix
        if self._cholesky is not None:
            arrays["cholesky"] = self._cholesky

        marginals_meta: dict[str, Any] = {}
        for idx, (col, m) in enumerate(self._marginals.items()):
            entry = {k: v for k, v in m.items() if k not in {"sorted_values", "cum_high"}}
            if "sorted_values" in m:
                key = f"marg_{idx}_sorted_values"
                arrays[key] = np.asarray(m["sorted_values"], dtype=np.float64)
                entry["sorted_values_key"] = key
            if "cum_high" in m:
                key = f"marg_{idx}_cum_high"
                arrays[key] = np.asarray(m["cum_high"], dtype=np.float64)
                entry["cum_high_key"] = key
            marginals_meta[col] = entry

        meta = {
            "feature_columns": self._feature_columns,
            "marginals": marginals_meta,
        }
        return meta, arrays

    def load_state(self, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        """Restore Copula parameters from safe JSON metadata and NumPy arrays."""
        self._feature_columns = list(meta["feature_columns"])
        self._corr_matrix = arrays.get("corr_matrix")
        self._cholesky = arrays.get("cholesky")
        self._marginals = {}
        for col, entry in meta["marginals"].items():
            restored = dict(entry)
            if "sorted_values_key" in restored:
                restored["sorted_values"] = arrays[restored.pop("sorted_values_key")]
            if "cum_high_key" in restored:
                restored["cum_high"] = arrays[restored.pop("cum_high_key")]
            self._marginals[col] = restored
        self.fitted = True
