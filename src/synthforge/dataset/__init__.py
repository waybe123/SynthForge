"""Dataset loading, schema inference, profiling, and leak-free splitting."""

from synthforge.dataset.io import load_dataset, resolve_format_info, save_dataset
from synthforge.dataset.schema import ColumnSchema, ColumnType, DatasetSchema, profile_dataset
from synthforge.dataset.split import (
    DatasetSplits,
    assert_no_exact_row_leakage,
    split_dataset,
)

__all__ = [
    "ColumnSchema",
    "ColumnType",
    "DatasetSchema",
    "DatasetSplits",
    "assert_no_exact_row_leakage",
    "load_dataset",
    "profile_dataset",
    "resolve_format_info",
    "save_dataset",
    "split_dataset",
]
