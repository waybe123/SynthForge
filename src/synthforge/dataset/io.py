"""Dataset loading and safe export utilities."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthforge.exceptions import DataLoadingError, DependencyMissingError

DEFAULT_MAX_FILE_BYTES = 250 * 1024 * 1024  # 250 MB safety limit
DEFAULT_MAX_ROWS = 2_000_000
DEFAULT_MAX_COLS = 2_000


def load_dataset(
    source: str | Path | pd.DataFrame | np.ndarray,
    *,
    columns: Sequence[str] | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_rows: int = DEFAULT_MAX_ROWS,
    max_cols: int = DEFAULT_MAX_COLS,
    datetime_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load tabular data from file path, DataFrame, or NumPy array with validation limits."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    elif isinstance(source, np.ndarray):
        arr = np.asarray(source)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim != 2:
            raise DataLoadingError(f"NumPy array must be 1D or 2D, got shape {arr.shape}.")
        col_names = (
            list(columns)
            if columns is not None
            else [f"feature_{i}" for i in range(arr.shape[1])]
        )
        if len(col_names) != arr.shape[1]:
            raise DataLoadingError(
                f"Expected {arr.shape[1]} column names, got {len(col_names)}."
            )
        df = pd.DataFrame(arr, columns=col_names)
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise DataLoadingError(f"Dataset file does not exist: {path}")
        size_bytes = path.stat().st_size
        if size_bytes > max_file_bytes:
            raise DataLoadingError(
                f"File {path} ({size_bytes} bytes) exceeds max_file_bytes={max_file_bytes}."
            )
        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path)
        elif suffix == ".json":
            df = pd.read_json(path)
        elif suffix in {".jsonl", ".ndjson"}:
            df = pd.read_json(path, lines=True)
        elif suffix == ".parquet":
            try:
                df = pd.read_parquet(path)
            except ImportError as exc:
                raise DependencyMissingError(
                    "Parquet support requires optional dependency 'pyarrow'."
                ) from exc
        elif suffix in {".xlsx", ".xls"}:
            try:
                df = pd.read_excel(path)
            except ImportError as exc:
                raise DependencyMissingError(
                    "Excel support requires optional dependency 'openpyxl'."
                ) from exc
        else:
            raise DataLoadingError(f"Unsupported dataset file extension: {suffix!r}")
    else:
        raise DataLoadingError(f"Unsupported dataset source type: {type(source).__name__}")

    if df.empty:
        raise DataLoadingError("Loaded dataset has zero rows.")
    if len(df) > max_rows:
        raise DataLoadingError(f"Dataset row count ({len(df)}) exceeds max_rows={max_rows}.")
    if len(df.columns) > max_cols:
        raise DataLoadingError(
            f"Dataset column count ({len(df.columns)}) exceeds max_cols={max_cols}."
        )

    df.columns = [str(c) for c in df.columns]
    if datetime_columns:
        for col in datetime_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def save_dataset(
    df: pd.DataFrame,
    destination: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Safely export a DataFrame to CSV, JSON, JSONL, Parquet, or Excel without silent overwrite."""
    path = Path(destination)
    if path.exists() and not overwrite:
        raise DataLoadingError(
            f"Refusing to silently overwrite existing file: {path}. Pass overwrite=True to replace."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix == ".json":
        df.to_json(path, orient="records", indent=2, date_format="iso")
    elif suffix in {".jsonl", ".ndjson"}:
        df.to_json(path, orient="records", lines=True, date_format="iso")
    elif suffix == ".parquet":
        try:
            df.to_parquet(path, index=False)
        except ImportError as exc:
            raise DependencyMissingError(
                "Parquet export requires optional dependency 'pyarrow'."
            ) from exc
    elif suffix in {".xlsx", ".xls"}:
        try:
            df.to_excel(path, index=False)
        except ImportError as exc:
            raise DependencyMissingError(
                "Excel export requires optional dependency 'openpyxl'."
            ) from exc
    else:
        raise DataLoadingError(f"Unsupported export extension: {suffix!r}")
    return path


def resolve_format_info(path: str | Path) -> dict[str, Any]:
    """Return metadata about a dataset file path."""
    p = Path(path)
    return {
        "path": str(p),
        "suffix": p.suffix.lower(),
        "exists": p.exists(),
        "size_bytes": p.stat().st_size if p.exists() and p.is_file() else 0,
    }
