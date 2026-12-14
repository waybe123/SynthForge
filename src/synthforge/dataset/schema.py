"""Dataset schema inference, validation, profiling, and identifier detection."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from synthforge.exceptions import SchemaValidationError


class ColumnType(str, Enum):
    """Supported semantic tabular column types."""

    CONTINUOUS = "continuous"
    DISCRETE = "discrete"
    INTEGER = "integer"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    IDENTIFIER = "identifier"


_ID_NAME_PATTERN = re.compile(r"(^id$|_id$|^uuid$|^guid$|_key$|^pk$|identifier)", re.IGNORECASE)


@dataclass
class ColumnSchema:
    """Schema specification and observed statistics for one column."""

    name: str
    dtype: ColumnType
    nullable: bool = False
    missing_rate: float = 0.0
    unique_count: int = 0
    categories: list[Any] | None = None
    min_value: float | str | None = None
    max_value: float | str | None = None
    mean: float | None = None
    std: float | None = None
    identifier_strategy: str = "uuid"  # "sequential" | "uuid" | "hash"
    id_prefix: str = "id_"
    datetime_format: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dtype"] = self.dtype.value
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColumnSchema:
        payload = dict(data)
        payload["dtype"] = ColumnType(payload["dtype"])
        return cls(**payload)


@dataclass
class DatasetSchema:
    """Schema definition and validation engine for tabular datasets."""

    columns: dict[str, ColumnSchema] = field(default_factory=dict)
    column_order: list[str] = field(default_factory=list)
    primary_key: str | None = None
    target_column: str | None = None

    @classmethod
    def infer(
        cls,
        df: pd.DataFrame,
        *,
        overrides: dict[str, ColumnType | str] | None = None,
        identifier_columns: list[str] | None = None,
        datetime_columns: list[str] | None = None,
        primary_key: str | None = None,
        target_column: str | None = None,
        discrete_threshold: int = 20,
    ) -> DatasetSchema:
        """Infer a DatasetSchema from a DataFrame with optional manual overrides."""
        if df.empty:
            raise SchemaValidationError("Cannot infer schema from an empty DataFrame.")

        overrides = overrides or {}
        id_set = set(identifier_columns or [])
        dt_set = set(datetime_columns or [])
        if primary_key:
            id_set.add(primary_key)

        columns: dict[str, ColumnSchema] = {}
        order = [str(c) for c in df.columns]

        for col in order:
            series = df[col]
            missing_rate = float(series.isna().mean())
            nullable = missing_rate > 0.0
            non_null = series.dropna()
            unique_count = int(non_null.nunique())

            if col in overrides:
                raw_type = overrides[col]
                col_type = (
                    raw_type if isinstance(raw_type, ColumnType) else ColumnType(str(raw_type))
                )
            elif col in id_set:
                col_type = ColumnType.IDENTIFIER
            elif col in dt_set or pd.api.types.is_datetime64_any_dtype(series):
                col_type = ColumnType.DATETIME
            else:
                col_type = _infer_column_type(
                    col=col,
                    series=series,
                    non_null=non_null,
                    unique_count=unique_count,
                    total_rows=len(df),
                    discrete_threshold=discrete_threshold,
                    is_target=(col == target_column),
                )

            col_schema = _build_column_schema(
                name=col,
                col_type=col_type,
                non_null=non_null,
                nullable=nullable,
                missing_rate=missing_rate,
                unique_count=unique_count,
            )
            columns[col] = col_schema

        if primary_key is None:
            for col in order:
                if columns[col].dtype == ColumnType.IDENTIFIER and columns[col].unique_count == len(
                    df
                ):
                    primary_key = col
                    break

        return cls(
            columns=columns,
            column_order=order,
            primary_key=primary_key,
            target_column=target_column,
        )

    def validate(self, df: pd.DataFrame, *, strict: bool = True) -> list[str]:
        """Validate a DataFrame against this schema and return violation warnings/errors."""
        issues: list[str] = []
        missing_cols = [c for c in self.column_order if c not in df.columns]
        if missing_cols:
            issues.append(f"Missing expected columns: {missing_cols}")

        extra_cols = [c for c in df.columns if c not in self.columns]
        if extra_cols:
            issues.append(f"Unexpected extra columns: {extra_cols}")

        for col in self.column_order:
            if col not in df.columns:
                continue
            spec = self.columns[col]
            s = df[col]
            if not spec.nullable and s.isna().any():
                issues.append(f"Column {col!r} contains nulls despite nullable=False.")
            non_null = s.dropna()
            if non_null.empty:
                continue
            if spec.dtype in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
                numeric = pd.to_numeric(non_null, errors="coerce")
                if numeric.isna().any():
                    issues.append(f"Column {col!r} contains non-numeric values.")
                elif spec.dtype == ColumnType.INTEGER:
                    if not np.allclose(numeric.to_numpy(dtype=float) % 1.0, 0.0):
                        issues.append(f"Integer column {col!r} contains fractional values.")
            elif spec.dtype == ColumnType.BOOLEAN:
                valid_bool = {True, False, "true", "false", "True", "False"}
                if not set(non_null.unique()).issubset(valid_bool):
                    issues.append(f"Boolean column {col!r} contains invalid boolean values.")
            elif spec.dtype == ColumnType.DATETIME:
                parsed = pd.to_datetime(non_null, errors="coerce")
                if parsed.isna().any():
                    issues.append(f"Datetime column {col!r} contains unparseable timestamps.")
            elif spec.dtype == ColumnType.CATEGORICAL and spec.categories is not None:
                unseen = set(non_null.astype(str).unique()) - {str(c) for c in spec.categories}
                if unseen:
                    issues.append(f"Categorical column {col!r} contains unseen values: {sorted(unseen)[:5]}")

        if strict and issues:
            raise SchemaValidationError("; ".join(issues))
        return issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "column_order": list(self.column_order),
            "primary_key": self.primary_key,
            "target_column": self.target_column,
            "columns": {k: v.to_dict() for k, v in self.columns.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetSchema:
        return cls(
            column_order=list(data["column_order"]),
            primary_key=data.get("primary_key"),
            target_column=data.get("target_column"),
            columns={k: ColumnSchema.from_dict(v) for k, v in data["columns"].items()},
        )

    def get_columns_by_type(self, *types: ColumnType) -> list[str]:
        type_set = set(types)
        return [c for c in self.column_order if self.columns[c].dtype in type_set]

    @property
    def numeric_columns(self) -> list[str]:
        return self.get_columns_by_type(
            ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER
        )

    @property
    def categorical_columns(self) -> list[str]:
        return self.get_columns_by_type(ColumnType.CATEGORICAL, ColumnType.BOOLEAN)

    @property
    def identifier_columns(self) -> list[str]:
        return self.get_columns_by_type(ColumnType.IDENTIFIER)

    @property
    def datetime_columns(self) -> list[str]:
        return self.get_columns_by_type(ColumnType.DATETIME)


def _infer_column_type(
    *,
    col: str,
    series: pd.Series,
    non_null: pd.Series,
    unique_count: int,
    total_rows: int,
    discrete_threshold: int,
    is_target: bool,
) -> ColumnType:
    if pd.api.types.is_bool_dtype(series):
        return ColumnType.BOOLEAN

    if pd.api.types.is_datetime64_any_dtype(series):
        return ColumnType.DATETIME

    # Detect explicit ID columns carefully without misclassifying regular continuous metrics
    if not is_target and total_rows >= 10 and unique_count == total_rows:
        if _ID_NAME_PATTERN.search(col):
            return ColumnType.IDENTIFIER
        if pd.api.types.is_integer_dtype(series) or pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            # Monotonic sequential integers or string IDs with ID-like uniqueness
            if pd.api.types.is_integer_dtype(series) and non_null.is_monotonic_increasing:
                return ColumnType.IDENTIFIER
            if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
                return ColumnType.IDENTIFIER

    if pd.api.types.is_integer_dtype(series):
        if unique_count == 2 and set(non_null.unique()).issubset({0, 1}) and not is_target:
            return ColumnType.BOOLEAN
        if unique_count <= discrete_threshold:
            return ColumnType.DISCRETE
        return ColumnType.INTEGER

    if pd.api.types.is_float_dtype(series):
        # Check if float column actually stores whole integers (common when NaNs exist)
        vals = non_null.to_numpy(dtype=float)
        if np.all(np.isfinite(vals)) and np.allclose(vals % 1.0, 0.0):
            if unique_count == 2 and set(np.unique(vals)).issubset({0.0, 1.0}) and not is_target:
                return ColumnType.BOOLEAN
            if unique_count <= discrete_threshold:
                return ColumnType.DISCRETE
            return ColumnType.INTEGER
        return ColumnType.CONTINUOUS

    # Object / string / category
    if non_null.empty:
        return ColumnType.CATEGORICAL

    sample = non_null.astype(str).head(100)
    # Try datetime parsing only when strings look like ISO/date strings, not plain words/numbers
    date_like = sample.str.contains(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", regex=True).mean()
    if date_like >= 0.8:
        parsed = pd.to_datetime(non_null, errors="coerce")
        if parsed.notna().mean() >= 0.95:
            return ColumnType.DATETIME

    lowered = set(sample.str.lower().unique())
    if lowered.issubset({"true", "false"}):
        return ColumnType.BOOLEAN

    return ColumnType.CATEGORICAL


def _build_column_schema(
    *,
    name: str,
    col_type: ColumnType,
    non_null: pd.Series,
    nullable: bool,
    missing_rate: float,
    unique_count: int,
) -> ColumnSchema:
    if col_type == ColumnType.IDENTIFIER:
        is_int_id = pd.api.types.is_integer_dtype(non_null)
        strategy = "sequential" if is_int_id else "uuid"
        return ColumnSchema(
            name=name,
            dtype=col_type,
            nullable=nullable,
            missing_rate=round(missing_rate, 6),
            unique_count=unique_count,
            identifier_strategy=strategy,
            id_prefix=f"{name}_",
        )

    if col_type in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
        vals = pd.to_numeric(non_null, errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size == 0:
            return ColumnSchema(
                name=name,
                dtype=col_type,
                nullable=nullable,
                missing_rate=round(missing_rate, 6),
                unique_count=unique_count,
            )
        return ColumnSchema(
            name=name,
            dtype=col_type,
            nullable=nullable,
            missing_rate=round(missing_rate, 6),
            unique_count=unique_count,
            min_value=float(np.min(vals)),
            max_value=float(np.max(vals)),
            mean=float(np.mean(vals)),
            std=float(np.std(vals, ddof=0)),
        )

    if col_type == ColumnType.DATETIME:
        parsed = pd.to_datetime(non_null, errors="coerce").dropna()
        if parsed.empty:
            return ColumnSchema(
                name=name,
                dtype=col_type,
                nullable=nullable,
                missing_rate=round(missing_rate, 6),
                unique_count=unique_count,
            )
        return ColumnSchema(
            name=name,
            dtype=col_type,
            nullable=nullable,
            missing_rate=round(missing_rate, 6),
            unique_count=unique_count,
            min_value=parsed.min().isoformat(),
            max_value=parsed.max().isoformat(),
        )

    if col_type == ColumnType.BOOLEAN:
        return ColumnSchema(
            name=name,
            dtype=col_type,
            nullable=nullable,
            missing_rate=round(missing_rate, 6),
            unique_count=unique_count,
            categories=[False, True],
        )

    cats = sorted(non_null.astype(str).unique().tolist())
    return ColumnSchema(
        name=name,
        dtype=ColumnType.CATEGORICAL,
        nullable=nullable,
        missing_rate=round(missing_rate, 6),
        unique_count=unique_count,
        categories=cats,
    )


def profile_dataset(df: pd.DataFrame, schema: DatasetSchema | None = None) -> dict[str, Any]:
    """Produce missingness, duplicates, cardinality, outliers, distributions, and correlations."""
    inferred = schema or DatasetSchema.infer(df)
    duplicate_rows = int(df.duplicated().sum())
    missing_summary = {col: round(float(df[col].isna().mean()), 6) for col in df.columns}
    cardinality = {col: int(df[col].nunique(dropna=True)) for col in df.columns}

    distributions: dict[str, Any] = {}
    outliers: dict[str, Any] = {}
    for col in inferred.numeric_columns:
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size == 0:
            continue
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_outliers = int(np.sum((vals < lower) | (vals > upper)))
        distributions[col] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals, ddof=0)), 6),
            "min": round(float(np.min(vals)), 6),
            "q25": round(float(q1), 6),
            "median": round(float(med), 6),
            "q75": round(float(q3), 6),
            "max": round(float(np.max(vals)), 6),
        }
        outliers[col] = {
            "iqr_outlier_count": iqr_outliers,
            "iqr_outlier_rate": round(float(iqr_outliers / vals.size), 6),
        }

    for col in inferred.categorical_columns:
        vc = df[col].dropna().astype(str).value_counts(normalize=True)
        distributions[col] = {str(k): round(float(v), 6) for k, v in vc.head(20).items()}

    num_cols = inferred.numeric_columns
    corr_pearson: dict[str, dict[str, float]] = {}
    corr_spearman: dict[str, dict[str, float]] = {}
    if len(num_cols) >= 2:
        num_df = df[num_cols].apply(pd.to_numeric, errors="coerce")
        p_mat = num_df.corr(method="pearson").fillna(0.0).round(4)
        s_mat = num_df.corr(method="spearman").fillna(0.0).round(4)
        corr_pearson = p_mat.to_dict()
        corr_spearman = s_mat.to_dict()

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": duplicate_rows,
        "duplicate_rate": round(float(duplicate_rows / len(df)), 6),
        "missing_rates": missing_summary,
        "cardinality": cardinality,
        "distributions": distributions,
        "outliers": outliers,
        "pearson_correlation": corr_pearson,
        "spearman_correlation": corr_spearman,
        "schema": inferred.to_dict(),
    }
