"""Reversible mixed-type tabular data transformation engine."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, StandardScaler

from synthforge.dataset.schema import ColumnType, DatasetSchema
from synthforge.exceptions import SchemaValidationError


@dataclass
class FeatureSlice:
    """Metadata describing a contiguous slice in the transformed matrix."""

    column: str
    kind: str  # "numeric", "onehot", "ordinal", "missing_indicator", "datetime"
    start: int
    end: int
    categories: list[Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureSlice:
        return cls(**data)


@dataclass
class _ColumnTransformState:
    """Fitted state for one non-identifier column."""

    name: str
    col_type: ColumnType
    has_missing_indicator: bool = False
    fill_value: float | str | bool | None = None
    scaler_kind: str = "standard"
    scaler_params: dict[str, Any] = field(default_factory=dict)
    categories: list[Any] = field(default_factory=list)
    categorical_encoding: str = "onehot"
    datetime_min_ts: float = 0.0
    datetime_max_ts: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["col_type"] = self.col_type.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _ColumnTransformState:
        d = dict(data)
        d["col_type"] = ColumnType(d["col_type"])
        return cls(**d)


class DataTransformer:
    """Reversible preprocessor for mixed-type tabular data.

    Fits strictly on training data and supports inverse transformations
    that restore original data types, categories, datetimes, missingness,
    and generated unique identifiers.
    """

    def __init__(
        self,
        *,
        numeric_scaler: str = "standard",
        categorical_encoding: str = "onehot",
        add_missing_indicators: bool = True,
        clip_inverse_to_observed_bounds: bool = False,
        seed: int = 42,
    ) -> None:
        if numeric_scaler not in {"standard", "minmax", "quantile"}:
            raise ValueError(f"Unsupported numeric_scaler: {numeric_scaler!r}")
        if categorical_encoding not in {"onehot", "ordinal"}:
            raise ValueError(f"Unsupported categorical_encoding: {categorical_encoding!r}")
        self.numeric_scaler = numeric_scaler
        self.categorical_encoding = categorical_encoding
        self.add_missing_indicators = add_missing_indicators
        self.clip_inverse_to_observed_bounds = clip_inverse_to_observed_bounds
        self.seed = seed

        self.schema: DatasetSchema | None = None
        self.fitted: bool = False
        self.feature_slices: list[FeatureSlice] = []
        self.output_dim: int = 0
        self._states: dict[str, _ColumnTransformState] = {}
        self._scalers: dict[str, Any] = {}

    def fit(self, df: pd.DataFrame, schema: DatasetSchema | None = None) -> DataTransformer:
        """Fit transformation parameters strictly on the provided training DataFrame."""
        if df.empty:
            raise SchemaValidationError("Cannot fit DataTransformer on empty DataFrame.")
        self.schema = schema or DatasetSchema.infer(df)
        self.schema.validate(df, strict=False)

        self.feature_slices = []
        self._states = {}
        self._scalers = {}
        cursor = 0

        for col in self.schema.column_order:
            col_spec = self.schema.columns[col]
            if col_spec.dtype == ColumnType.IDENTIFIER:
                continue

            series = df[col]
            has_na = bool(series.isna().any())
            use_indicator = self.add_missing_indicators and (has_na or col_spec.nullable)

            if col_spec.dtype in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
                numeric = pd.to_numeric(series, errors="coerce")
                median_val = float(numeric.median()) if numeric.notna().any() else 0.0
                filled = numeric.fillna(median_val).to_numpy(dtype=np.float64).reshape(-1, 1)
                scaler, params = self._fit_numeric_scaler(filled, len(df))
                self._scalers[col] = scaler
                self._states[col] = _ColumnTransformState(
                    name=col,
                    col_type=col_spec.dtype,
                    has_missing_indicator=use_indicator,
                    fill_value=median_val,
                    scaler_kind=self.numeric_scaler,
                    scaler_params=params,
                )
                self.feature_slices.append(
                    FeatureSlice(column=col, kind="numeric", start=cursor, end=cursor + 1)
                )
                cursor += 1

            elif col_spec.dtype == ColumnType.DATETIME:
                parsed = pd.to_datetime(series, errors="coerce")
                ts_sec = np.where(parsed.notna(), parsed.astype("int64") / 1e9, np.nan)
                valid_ts = ts_sec[~np.isnan(ts_sec)]
                med_ts = float(np.median(valid_ts)) if valid_ts.size > 0 else 0.0
                filled_ts = np.where(np.isnan(ts_sec), med_ts, ts_sec).reshape(-1, 1)
                min_ts = float(np.min(filled_ts))
                max_ts = float(np.max(filled_ts))
                if np.isclose(min_ts, max_ts):
                    max_ts = min_ts + 1.0
                scaler = MinMaxScaler(feature_range=(0.0, 1.0))
                scaler.fit(filled_ts)
                self._scalers[col] = scaler
                self._states[col] = _ColumnTransformState(
                    name=col,
                    col_type=col_spec.dtype,
                    has_missing_indicator=use_indicator,
                    fill_value=med_ts,
                    scaler_kind="minmax",
                    scaler_params={
                        "data_min": scaler.data_min_.tolist(),
                        "data_max": scaler.data_max_.tolist(),
                        "scale": scaler.scale_.tolist(),
                        "min": scaler.min_.tolist(),
                    },
                    datetime_min_ts=min_ts,
                    datetime_max_ts=max_ts,
                )
                # Store normalized timestamp + cyclic month/day-of-week sin-cos (5 dims)
                self.feature_slices.append(
                    FeatureSlice(column=col, kind="datetime", start=cursor, end=cursor + 5)
                )
                cursor += 5

            elif col_spec.dtype == ColumnType.BOOLEAN:
                non_null = series.dropna()
                mode_bool = bool(non_null.mode().iloc[0]) if not non_null.empty else False
                cats = [False, True]
                self._states[col] = _ColumnTransformState(
                    name=col,
                    col_type=col_spec.dtype,
                    has_missing_indicator=use_indicator,
                    fill_value=mode_bool,
                    categories=cats,
                    categorical_encoding=self.categorical_encoding,
                )
                width = 2 if self.categorical_encoding == "onehot" else 1
                kind = "onehot" if self.categorical_encoding == "onehot" else "ordinal"
                self.feature_slices.append(
                    FeatureSlice(column=col, kind=kind, start=cursor, end=cursor + width, categories=cats)
                )
                cursor += width

            elif col_spec.dtype == ColumnType.CATEGORICAL:
                non_null = series.dropna().astype(str)
                cats = (
                    [str(c) for c in col_spec.categories]
                    if col_spec.categories
                    else sorted(non_null.unique().tolist())
                )
                if not cats:
                    cats = ["__missing__"]
                mode_cat = str(non_null.mode().iloc[0]) if not non_null.empty else cats[0]
                self._states[col] = _ColumnTransformState(
                    name=col,
                    col_type=col_spec.dtype,
                    has_missing_indicator=use_indicator,
                    fill_value=mode_cat,
                    categories=cats,
                    categorical_encoding=self.categorical_encoding,
                )
                if self.categorical_encoding == "onehot":
                    width = len(cats)
                    kind = "onehot"
                else:
                    width = 1
                    kind = "ordinal"
                self.feature_slices.append(
                    FeatureSlice(
                        column=col, kind=kind, start=cursor, end=cursor + width, categories=cats
                    )
                )
                cursor += width

            if use_indicator:
                self.feature_slices.append(
                    FeatureSlice(
                        column=col, kind="missing_indicator", start=cursor, end=cursor + 1
                    )
                )
                cursor += 1

        self.output_dim = cursor
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame into a float32 model-ready matrix."""
        if not self.fitted or self.schema is None:
            raise RuntimeError("DataTransformer must be fitted before transform().")

        n_rows = len(df)
        out = np.zeros((n_rows, self.output_dim), dtype=np.float32)

        for sl in self.feature_slices:
            col = sl.column
            state = self._states[col]
            series = df[col]

            if sl.kind == "missing_indicator":
                out[:, sl.start] = series.isna().to_numpy(dtype=np.float32)
                continue

            if sl.kind == "numeric":
                numeric = pd.to_numeric(series, errors="coerce")
                filled = numeric.fillna(float(state.fill_value or 0.0)).to_numpy(dtype=np.float64)
                transformed = self._scalers[col].transform(filled.reshape(-1, 1)).ravel()
                out[:, sl.start] = transformed.astype(np.float32)

            elif sl.kind == "datetime":
                parsed = pd.to_datetime(series, errors="coerce")
                ts_sec = np.where(parsed.notna(), parsed.astype("int64") / 1e9, np.nan)
                filled_ts = np.where(np.isnan(ts_sec), float(state.fill_value or 0.0), ts_sec)
                norm_ts = self._scalers[col].transform(filled_ts.reshape(-1, 1)).ravel()
                dt_filled = pd.to_datetime(filled_ts, unit="s")
                month_angle = 2.0 * np.pi * (dt_filled.month.to_numpy(dtype=float) - 1.0) / 12.0
                dow_angle = 2.0 * np.pi * dt_filled.day_of_week.to_numpy(dtype=float) / 7.0
                feats = np.column_stack(
                    [
                        norm_ts,
                        np.sin(month_angle),
                        np.cos(month_angle),
                        np.sin(dow_angle),
                        np.cos(dow_angle),
                    ]
                )
                out[:, sl.start : sl.end] = feats.astype(np.float32)

            elif sl.kind == "onehot":
                cats = state.categories
                cat_to_idx = {str(c): i for i, c in enumerate(cats)}
                filled = self._fill_categorical(series, state)
                for row_idx, val in enumerate(filled):
                    idx = cat_to_idx.get(str(val), 0)
                    out[row_idx, sl.start + idx] = 1.0

            elif sl.kind == "ordinal":
                cats = state.categories
                cat_to_idx = {str(c): i for i, c in enumerate(cats)}
                filled = self._fill_categorical(series, state)
                denom = max(1, len(cats) - 1)
                vals = np.array(
                    [cat_to_idx.get(str(v), 0) / denom for v in filled], dtype=np.float32
                )
                out[:, sl.start] = vals

        return out

    def fit_transform(self, df: pd.DataFrame, schema: DatasetSchema | None = None) -> np.ndarray:
        """Fit on df and return transformed matrix."""
        return self.fit(df, schema=schema).transform(df)

    def inverse_transform(
        self,
        matrix: np.ndarray,
        *,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """Reconstruct a DataFrame matching the original DatasetSchema."""
        if not self.fitted or self.schema is None:
            raise RuntimeError("DataTransformer must be fitted before inverse_transform().")
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.output_dim:
            raise ValueError(
                f"Expected matrix shape (*, {self.output_dim}), got {arr.shape}."
            )

        n_rows = arr.shape[0]
        rng_seed = self.seed if seed is None else seed
        missing_masks: dict[str, np.ndarray] = {}
        for sl in self.feature_slices:
            if sl.kind == "missing_indicator":
                missing_masks[sl.column] = arr[:, sl.start] >= 0.5

        reconstructed: dict[str, Any] = {}
        for sl in self.feature_slices:
            if sl.kind == "missing_indicator":
                continue
            col = sl.column
            state = self._states[col]
            col_spec = self.schema.columns[col]
            block = arr[:, sl.start : sl.end]

            if sl.kind == "numeric":
                inv = self._scalers[col].inverse_transform(block).ravel()
                if self.clip_inverse_to_observed_bounds:
                    if col_spec.min_value is not None:
                        inv = np.maximum(inv, float(col_spec.min_value))
                    if col_spec.max_value is not None:
                        inv = np.minimum(inv, float(col_spec.max_value))
                if col_spec.dtype in {ColumnType.INTEGER, ColumnType.DISCRETE}:
                    inv = np.rint(inv)
                if col in missing_masks and np.any(missing_masks[col]):
                    series = pd.Series(inv, dtype="float64")
                    series[missing_masks[col]] = np.nan
                    reconstructed[col] = series
                elif col_spec.dtype in {ColumnType.INTEGER, ColumnType.DISCRETE}:
                    reconstructed[col] = inv.astype(np.int64)
                else:
                    reconstructed[col] = inv.astype(np.float64)

            elif sl.kind == "datetime":
                norm_ts = np.clip(block[:, 0:1], -0.25, 1.25)
                ts_sec = self._scalers[col].inverse_transform(norm_ts).ravel()
                ts_sec = np.clip(ts_sec, -2e9, 4e9)
                dt_series = pd.to_datetime(np.rint(ts_sec), unit="s", errors="coerce")
                if col in missing_masks and np.any(missing_masks[col]):
                    dt_series = dt_series.mask(missing_masks[col], pd.NaT)
                reconstructed[col] = dt_series

            elif sl.kind == "onehot":
                cats = state.categories
                indices = np.argmax(block, axis=1)
                vals = [cats[int(i)] for i in indices]
                series = pd.Series(vals)
                if col_spec.dtype == ColumnType.BOOLEAN:
                    series = series.astype(bool)
                if col in missing_masks and np.any(missing_masks[col]):
                    series = series.astype(object)
                    series[missing_masks[col]] = np.nan
                reconstructed[col] = series

            elif sl.kind == "ordinal":
                cats = state.categories
                denom = max(1, len(cats) - 1)
                indices = np.rint(np.clip(block[:, 0], 0.0, 1.0) * denom).astype(int)
                vals = [cats[int(i)] for i in indices]
                series = pd.Series(vals)
                if col_spec.dtype == ColumnType.BOOLEAN:
                    series = series.astype(bool)
                if col in missing_masks and np.any(missing_masks[col]):
                    series = series.astype(object)
                    series[missing_masks[col]] = np.nan
                reconstructed[col] = series

        # Generate identifier columns cleanly with dedicated strategies
        for col in self.schema.identifier_columns:
            spec = self.schema.columns[col]
            reconstructed[col] = _generate_identifiers(
                count=n_rows,
                strategy=spec.identifier_strategy,
                prefix=spec.id_prefix,
                seed=rng_seed,
            )

        ordered_df = pd.DataFrame(
            {col: reconstructed[col] for col in self.schema.column_order if col in reconstructed}
        )
        return ordered_df

    def to_dict(self) -> dict[str, Any]:
        """Serialize transformer state to JSON-compatible dictionary."""
        if not self.fitted or self.schema is None:
            raise RuntimeError("Cannot serialize unfitted DataTransformer.")
        states_dict: dict[str, Any] = {}
        for col, state in self._states.items():
            d = state.to_dict()
            if state.scaler_kind == "quantile" and col in self._scalers:
                qt: QuantileTransformer = self._scalers[col]
                d["quantile_state"] = {
                    "quantiles": qt.quantiles_.tolist(),
                    "references": qt.references_.tolist(),
                    "n_quantiles": int(qt.n_quantiles_),
                    "output_distribution": qt.output_distribution,
                    "subsample": int(qt.subsample),
                }
            states_dict[col] = d
        return {
            "numeric_scaler": self.numeric_scaler,
            "categorical_encoding": self.categorical_encoding,
            "add_missing_indicators": self.add_missing_indicators,
            "clip_inverse_to_observed_bounds": self.clip_inverse_to_observed_bounds,
            "seed": self.seed,
            "output_dim": self.output_dim,
            "schema": self.schema.to_dict(),
            "feature_slices": [s.to_dict() for s in self.feature_slices],
            "states": states_dict,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataTransformer:
        """Restore a fitted DataTransformer from JSON-compatible dictionary."""
        obj = cls(
            numeric_scaler=data["numeric_scaler"],
            categorical_encoding=data["categorical_encoding"],
            add_missing_indicators=bool(data["add_missing_indicators"]),
            clip_inverse_to_observed_bounds=bool(data.get("clip_inverse_to_observed_bounds", False)),
            seed=int(data.get("seed", 42)),
        )
        obj.schema = DatasetSchema.from_dict(data["schema"])
        obj.output_dim = int(data["output_dim"])
        obj.feature_slices = [FeatureSlice.from_dict(s) for s in data["feature_slices"]]
        obj._states = {}
        obj._scalers = {}

        for col, raw_state in data["states"].items():
            q_state = raw_state.get("quantile_state")
            clean_state = {k: v for k, v in raw_state.items() if k != "quantile_state"}
            state = _ColumnTransformState.from_dict(clean_state)
            obj._states[col] = state
            if state.col_type in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
                obj._scalers[col] = _restore_numeric_scaler(state, q_state)
            elif state.col_type == ColumnType.DATETIME:
                sc = MinMaxScaler()
                sc.data_min_ = np.asarray(state.scaler_params["data_min"], dtype=np.float64)
                sc.data_max_ = np.asarray(state.scaler_params["data_max"], dtype=np.float64)
                sc.data_range_ = sc.data_max_ - sc.data_min_
                sc.scale_ = np.asarray(state.scaler_params["scale"], dtype=np.float64)
                sc.min_ = np.asarray(state.scaler_params["min"], dtype=np.float64)
                sc.n_features_in_ = 1
                sc.n_samples_seen_ = 1
                obj._scalers[col] = sc

        obj.fitted = True
        return obj

    def _fit_numeric_scaler(self, values: np.ndarray, n_rows: int) -> tuple[Any, dict[str, Any]]:
        if self.numeric_scaler == "standard":
            sc = StandardScaler()
            sc.fit(values)
            if np.any(sc.scale_ == 0):
                sc.scale_ = np.where(sc.scale_ == 0, 1.0, sc.scale_)
                sc.var_ = sc.scale_ ** 2
            return sc, {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "var": sc.var_.tolist()}

        if self.numeric_scaler == "minmax":
            sc = MinMaxScaler(feature_range=(0.0, 1.0))
            sc.fit(values)
            return sc, {
                "data_min": sc.data_min_.tolist(),
                "data_max": sc.data_max_.tolist(),
                "scale": sc.scale_.tolist(),
                "min": sc.min_.tolist(),
            }

        n_q = max(10, min(1000, n_rows))
        qt = QuantileTransformer(
            n_quantiles=n_q, output_distribution="normal", random_state=self.seed
        )
        qt.fit(values)
        return qt, {}

    @staticmethod
    def _fill_categorical(series: pd.Series, state: _ColumnTransformState) -> list[Any]:
        fill = state.fill_value
        if state.col_type == ColumnType.BOOLEAN:
            return [
                bool(fill) if pd.isna(v) else _parse_bool(v) for v in series.tolist()
            ]
        return [str(fill) if pd.isna(v) else str(v) for v in series.tolist()]


def _parse_bool(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return bool(int(val))
    return str(val).strip().lower() in {"true", "1", "yes"}


def _restore_numeric_scaler(state: _ColumnTransformState, q_state: dict[str, Any] | None) -> Any:
    if state.scaler_kind == "standard":
        sc = StandardScaler()
        sc.mean_ = np.asarray(state.scaler_params["mean"], dtype=np.float64)
        sc.scale_ = np.asarray(state.scaler_params["scale"], dtype=np.float64)
        sc.var_ = np.asarray(state.scaler_params["var"], dtype=np.float64)
        sc.n_features_in_ = 1
        sc.n_samples_seen_ = 1
        return sc
    if state.scaler_kind == "minmax":
        sc = MinMaxScaler()
        sc.data_min_ = np.asarray(state.scaler_params["data_min"], dtype=np.float64)
        sc.data_max_ = np.asarray(state.scaler_params["data_max"], dtype=np.float64)
        sc.data_range_ = sc.data_max_ - sc.data_min_
        sc.scale_ = np.asarray(state.scaler_params["scale"], dtype=np.float64)
        sc.min_ = np.asarray(state.scaler_params["min"], dtype=np.float64)
        sc.n_features_in_ = 1
        sc.n_samples_seen_ = 1
        return sc
    if q_state is None:
        raise ValueError("Missing quantile_state for QuantileTransformer restoration.")
    qt = QuantileTransformer(
        n_quantiles=q_state["n_quantiles"],
        output_distribution=q_state["output_distribution"],
        subsample=q_state["subsample"],
    )
    qt.quantiles_ = np.asarray(q_state["quantiles"], dtype=np.float64)
    qt.references_ = np.asarray(q_state["references"], dtype=np.float64)
    qt.n_quantiles_ = int(q_state["n_quantiles"])
    qt.n_features_in_ = 1
    return qt


def _generate_identifiers(
    *,
    count: int,
    strategy: str,
    prefix: str,
    seed: int,
) -> pd.Series:
    rng = np.random.default_rng(seed)
    if strategy == "sequential":
        return pd.Series(np.arange(1, count + 1, dtype=np.int64))
    if strategy == "hash":
        salt = int(rng.integers(0, 1_000_000_000))
        vals = [
            f"{prefix}{hashlib.sha256(f'{salt}:{i}'.encode()).hexdigest()[:12]}"
            for i in range(count)
        ]
        return pd.Series(vals, dtype=str)
    # Default: deterministic UUID-like strings seeded from RNG
    vals = []
    for _ in range(count):
        raw = rng.bytes(16)
        vals.append(str(uuid.UUID(bytes=raw)))
    return pd.Series(vals, dtype=str)
