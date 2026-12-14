"""Conditional synthetic data sampling (native conditioning and rejection fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from synthforge.dataset.schema import ColumnType
from synthforge.exceptions import ConditionalSamplingError
from synthforge.generators.base import BaseGenerator


@dataclass
class ConditionalGenerationResult:
    """Result wrapper documenting conditional generation mechanism and sample counts."""

    data: pd.DataFrame
    conditions: dict[str, Any]
    mechanism: str  # "native_neural_conditioning" | "rejection_sampling_fallback"
    requested_samples: int
    returned_samples: int
    note: str


class ConditionalSampler:
    """Conditional sampling coordinator across native CVAE/CGAN and unconditional models.

    Explicitly distinguishes native conditional generation (where the neural decoder or
    generator directly conditions on target features) from rejection sampling fallback
    (where unconditional samples are filtered post-hoc).
    """

    def __init__(self, generator: BaseGenerator, reference_train_df: pd.DataFrame | None = None) -> None:
        self.generator = generator
        self.reference_train_df = reference_train_df

    def validate_conditions(self, conditions: dict[str, Any]) -> None:
        """Ensure requested conditions exist in schema and are supported by training data."""
        schema = self.generator.schema
        if schema is None:
            raise ConditionalSamplingError("Generator schema is missing; fit generator first.")
        if not conditions:
            raise ConditionalSamplingError("At least one column condition must be specified.")

        for col, val in conditions.items():
            if col not in schema.columns:
                raise ConditionalSamplingError(f"Condition column {col!r} does not exist in schema.")
            spec = schema.columns[col]
            if spec.dtype == ColumnType.IDENTIFIER:
                raise ConditionalSamplingError(
                    f"Cannot condition on identifier column {col!r}."
                )
            if spec.dtype == ColumnType.BOOLEAN:
                valid_bool = {"true", "false", "1", "0", "True", "False"}
                if str(val) not in valid_bool:
                    raise ConditionalSamplingError(
                        f"Impossible/unsupported boolean condition {col}={val!r}."
                    )
            elif spec.categories is not None and str(val) not in {str(c) for c in spec.categories}:
                raise ConditionalSamplingError(
                    f"Impossible/unsupported condition {col}={val!r}; observed categories: {spec.categories}."
                )
            if spec.dtype in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
                try:
                    fval = float(val)
                except (TypeError, ValueError) as exc:
                    raise ConditionalSamplingError(
                        f"Numeric condition {col}={val!r} is not numeric."
                    ) from exc
                if spec.min_value is not None and fval < float(spec.min_value):
                    raise ConditionalSamplingError(
                        f"Condition {col}={val} is below training minimum {spec.min_value}."
                    )
                if spec.max_value is not None and fval > float(spec.max_value):
                    raise ConditionalSamplingError(
                        f"Condition {col}={val} is above training maximum {spec.max_value}."
                    )

        # Check joint support if reference training DataFrame is available
        if self.reference_train_df is not None and len(conditions) > 1:
            mask = pd.Series(True, index=self.reference_train_df.index)
            for col, val in conditions.items():
                spec = schema.columns[col]
                if spec.dtype in {ColumnType.CATEGORICAL, ColumnType.BOOLEAN}:
                    mask &= self.reference_train_df[col].astype(str) == str(val)
            if not mask.any():
                raise ConditionalSamplingError(
                    f"Joint categorical condition {conditions} has zero support in training data."
                )

    def sample(
        self,
        num_samples: int,
        *,
        conditions: dict[str, Any],
        seed: int = 42,
        max_rejection_rounds: int = 30,
        oversample_factor: int = 5,
    ) -> ConditionalGenerationResult:
        """Sample records matching the specified feature/class conditions."""
        self.validate_conditions(conditions)

        # Native conditional generation when generator was fitted with those conditional_columns
        gen_cond_cols = set(getattr(self.generator, "conditional_columns", []) or [])
        if self.generator.supports_native_conditioning and set(conditions.keys()).issubset(
            gen_cond_cols
        ):
            df = self.generator.generate(
                num_samples=num_samples,
                seed=seed,
                conditions=conditions,
            )
            return ConditionalGenerationResult(
                data=df,
                conditions=dict(conditions),
                mechanism="native_neural_conditioning",
                requested_samples=num_samples,
                returned_samples=len(df),
                note=(
                    "Generated directly via conditional neural architecture (CVAE/CGAN) "
                    "without post-hoc rejection filtering."
                ),
            )

        # Rejection sampling fallback for unconditional models (e.g. Gaussian Copula)
        collected: list[pd.DataFrame] = []
        total_kept = 0
        rounds = 0
        rng_seed = seed
        while total_kept < num_samples and rounds < max_rejection_rounds:
            rounds += 1
            batch_size = max(128, (num_samples - total_kept) * oversample_factor)
            cand = self.generator.generate(num_samples=batch_size, seed=rng_seed)
            rng_seed += 1
            mask = pd.Series(True, index=cand.index)
            for col, val in conditions.items():
                spec = self.generator.schema.columns[col]  # type: ignore[union-attr]
                if spec.dtype in {ColumnType.CATEGORICAL, ColumnType.BOOLEAN, ColumnType.INTEGER, ColumnType.DISCRETE}:
                    mask &= cand[col].astype(str) == str(val)
                else:
                    tol = max(1e-6, 0.05 * float(spec.std or 1.0))
                    mask &= (pd.to_numeric(cand[col], errors="coerce") - float(val)).abs() <= tol
            matched = cand.loc[mask]
            if not matched.empty:
                collected.append(matched)
                total_kept += len(matched)

        if total_kept == 0:
            raise ConditionalSamplingError(
                f"Rejection sampling found 0 matching rows for {conditions} in {rounds} rounds."
            )

        out = pd.concat(collected, ignore_index=True).iloc[:num_samples].reset_index(drop=True)
        return ConditionalGenerationResult(
            data=out,
            conditions=dict(conditions),
            mechanism="rejection_sampling_fallback",
            requested_samples=num_samples,
            returned_samples=len(out),
            note=(
                f"Generated via post-hoc rejection sampling in {rounds} rounds. Unlike native "
                "CVAE/CGAN conditioning, rejection sampling filters unconditional draws and can "
                "suffer low acceptance rates on rare conditions."
            ),
        )

    def sample_balanced(
        self,
        target_column: str,
        total_samples: int,
        *,
        seed: int = 42,
        class_distribution: dict[Any, float] | None = None,
    ) -> pd.DataFrame:
        """Generate class-balanced or custom-distribution synthetic records."""
        schema = self.generator.schema
        if schema is None or target_column not in schema.columns:
            raise ConditionalSamplingError(f"Unknown target_column: {target_column!r}")
        spec = schema.columns[target_column]
        categories = spec.categories
        if not categories:
            raise ConditionalSamplingError(
                f"Target column {target_column!r} has no discrete/categorical classes."
            )

        if class_distribution is not None:
            weights = {k: float(v) for k, v in class_distribution.items()}
            total_w = sum(weights.values())
            if total_w <= 0:
                raise ConditionalSamplingError("class_distribution weights must sum to > 0.")
            counts = {
                k: int(round(total_samples * (w / total_w))) for k, w in weights.items()
            }
        else:
            per_class = total_samples // len(categories)
            rem = total_samples % len(categories)
            counts = {
                cat: per_class + (1 if idx < rem else 0)
                for idx, cat in enumerate(categories)
            }

        # Adjust rounding difference on first key
        diff = total_samples - sum(counts.values())
        if diff != 0 and counts:
            first_key = next(iter(counts))
            counts[first_key] = max(0, counts[first_key] + diff)

        frames: list[pd.DataFrame] = []
        for idx, (cat, count) in enumerate(counts.items()):
            if count <= 0:
                continue
            res = self.sample(count, conditions={target_column: cat}, seed=seed + idx * 17)
            frames.append(res.data)

        combined = pd.concat(frames, ignore_index=True)
        return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
