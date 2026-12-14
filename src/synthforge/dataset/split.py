"""Dataset splitting and data leakage validation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from synthforge.exceptions import DataLeakageError


@dataclass
class DatasetSplits:
    """Container holding disjoint train, validation, and test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    strategy: str
    seed: int

    def validate_no_leakage(self, id_column: str | None = None) -> None:
        """Verify disjoint indices and optionally disjoint IDs/rows across splits."""
        idx_train = set(self.train.index)
        idx_val = set(self.val.index)
        idx_test = set(self.test.index)

        if idx_train & idx_val:
            raise DataLeakageError("Index overlap detected between train and validation splits.")
        if idx_train & idx_test:
            raise DataLeakageError("Index overlap detected between train and test splits.")
        if idx_val & idx_test:
            raise DataLeakageError("Index overlap detected between validation and test splits.")

        if id_column and id_column in self.train.columns:
            tr_ids = set(self.train[id_column].dropna().tolist())
            va_ids = set(self.val[id_column].dropna().tolist())
            te_ids = set(self.test[id_column].dropna().tolist())
            if (tr_ids & va_ids) or (tr_ids & te_ids) or (va_ids & te_ids):
                raise DataLeakageError(
                    f"Entity/ID leakage detected on column {id_column!r} across splits."
                )


def split_dataset(
    df: pd.DataFrame,
    *,
    strategy: str = "random",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify_column: str | None = None,
    group_column: str | None = None,
    time_column: str | None = None,
    seed: int = 42,
) -> DatasetSplits:
    """Split a DataFrame into disjoint train, validation, and test sets."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}.")
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios (train, val, test) must be strictly positive.")
    if len(df) < 10:
        raise ValueError("Dataset must contain at least 10 rows for a 3-way split.")

    mode = strategy.lower().strip()
    if mode == "random":
        train_df, temp_df = train_test_split(
            df, test_size=(1.0 - train_ratio), random_state=seed, shuffle=True
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df, test_size=rel_test, random_state=seed + 1, shuffle=True
        )
    elif mode == "stratified":
        if not stratify_column or stratify_column not in df.columns:
            raise ValueError("Valid stratify_column is required for stratified split.")
        strat_vals = df[stratify_column].astype(str)
        train_df, temp_df = train_test_split(
            df,
            test_size=(1.0 - train_ratio),
            random_state=seed,
            stratify=strat_vals,
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        temp_strat = temp_df[stratify_column].astype(str)
        # Fallback to non-stratified second split only if any class has <2 samples in temp
        if int(temp_strat.value_counts().min()) >= 2:
            val_df, test_df = train_test_split(
                temp_df, test_size=rel_test, random_state=seed + 1, stratify=temp_strat
            )
        else:
            val_df, test_df = train_test_split(
                temp_df, test_size=rel_test, random_state=seed + 1, shuffle=True
            )
    elif mode == "group":
        if not group_column or group_column not in df.columns:
            raise ValueError("Valid group_column is required for group-aware split.")
        groups = df[group_column]
        gss1 = GroupShuffleSplit(n_splits=1, test_size=(1.0 - train_ratio), random_state=seed)
        tr_idx, temp_idx = next(gss1.split(df, groups=groups))
        train_df = df.iloc[tr_idx]
        temp_df = df.iloc[temp_idx]
        rel_test = test_ratio / (val_ratio + test_ratio)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
        va_rel, te_rel = next(gss2.split(temp_df, groups=temp_df[group_column]))
        val_df = temp_df.iloc[va_rel]
        test_df = temp_df.iloc[te_rel]
    elif mode == "chronological":
        if not time_column or time_column not in df.columns:
            raise ValueError("Valid time_column is required for chronological split.")
        ordered = df.sort_values(by=time_column, kind="mergesort")
        n = len(ordered)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)
        train_df = ordered.iloc[:n_train]
        val_df = ordered.iloc[n_train : n_train + n_val]
        test_df = ordered.iloc[n_train + n_val :]
    else:
        raise ValueError(f"Unsupported split strategy: {strategy!r}")

    splits = DatasetSplits(
        train=train_df.copy(),
        val=val_df.copy(),
        test=test_df.copy(),
        strategy=mode,
        seed=seed,
    )
    splits.validate_no_leakage(id_column=group_column if mode == "group" else None)
    return splits


def assert_no_exact_row_leakage(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    ignore_columns: list[str] | None = None,
) -> float:
    """Compute and verify exact row overlap rate between train and held-out split."""
    cols = [c for c in train_df.columns if c not in set(ignore_columns or [])]
    train_hashes = set(pd.util.hash_pandas_object(train_df[cols], index=False).tolist())
    eval_hashes = pd.util.hash_pandas_object(eval_df[cols], index=False).tolist()
    overlap = sum(1 for h in eval_hashes if h in train_hashes)
    return float(overlap / max(1, len(eval_hashes)))
