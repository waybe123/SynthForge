"""Unified public pipeline facade (SyntheticDataGenerator)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthforge.constraints.validator import ConstraintValidator
from synthforge.dataset.io import load_dataset, save_dataset
from synthforge.dataset.schema import DatasetSchema
from synthforge.exceptions import GeneratorNotFittedError
from synthforge.generators.base import BaseGenerator
from synthforge.generators.baselines import (
    BootstrapGenerator,
    CategoricalFrequencyGenerator,
    EmpiricalGenerator,
    GaussianGenerator,
    IndependentMarginalGenerator,
)
from synthforge.generators.conditional import ConditionalSampler
from synthforge.generators.copula import GaussianCopulaGenerator
from synthforge.generators.gan import GANGenerator
from synthforge.generators.vae import VAEGenerator
from synthforge.hardware import get_cuda_peak_memory_mb, get_process_memory_mb
from synthforge.serialization.store import load_model, save_model


def _build_generator(method: str, **kwargs: Any) -> BaseGenerator:
    m = method.lower().strip()
    if m == "copula":
        return GaussianCopulaGenerator(**kwargs)
    if m == "vae":
        return VAEGenerator(**kwargs)
    if m == "gan":
        return GANGenerator(**kwargs)
    if m == "independent":
        return IndependentMarginalGenerator(**kwargs)
    if m == "empirical":
        return EmpiricalGenerator(**kwargs)
    if m == "gaussian":
        return GaussianGenerator(**kwargs)
    if m == "categorical_frequency":
        return CategoricalFrequencyGenerator(**kwargs)
    if m == "bootstrap":
        return BootstrapGenerator(**kwargs)
    raise ValueError(
        f"Unsupported generation method: {method!r}. Expected one of "
        "['independent', 'empirical', 'gaussian', 'categorical_frequency', "
        "'bootstrap', 'copula', 'vae', 'gan']."
    )


class SyntheticDataGenerator:
    """High-level facade orchestrating schema inference, training, sampling, constraints, and persistence."""

    def __init__(
        self,
        method: str = "copula",
        *,
        constraints: ConstraintValidator | None = None,
        seed: int = 42,
        device: str = "auto",
        **model_kwargs: Any,
    ) -> None:
        self.method = method.lower().strip()
        self.constraints = constraints or ConstraintValidator()
        self.seed = seed
        self.device = device
        self.model_kwargs = dict(model_kwargs)
        self.generator: BaseGenerator = _build_generator(
            self.method, seed=seed, device=device, **model_kwargs
        )
        self.last_generation_metadata: dict[str, Any] = {}
        self._train_reference_df: pd.DataFrame | None = None

    @property
    def schema(self) -> DatasetSchema | None:
        return self.generator.schema

    @property
    def training_metadata(self) -> dict[str, Any]:
        return self.generator.training_metadata

    @property
    def training_history(self) -> list[dict[str, float]]:
        return self.generator.training_history

    def fit(
        self,
        data: str | Path | pd.DataFrame | np.ndarray,
        *,
        schema: DatasetSchema | None = None,
        val_data: str | Path | pd.DataFrame | np.ndarray | None = None,
        target_column: str | None = None,
        identifier_columns: list[str] | None = None,
        datetime_columns: list[str] | None = None,
    ) -> SyntheticDataGenerator:
        """Load training data (if needed), infer schema, and fit the underlying generator."""
        train_df = load_dataset(data, datetime_columns=datetime_columns)
        val_df = (
            load_dataset(val_data, datetime_columns=datetime_columns)
            if val_data is not None
            else None
        )
        resolved_schema = schema or DatasetSchema.infer(
            train_df,
            identifier_columns=identifier_columns,
            datetime_columns=datetime_columns,
            target_column=target_column,
        )
        self._train_reference_df = train_df
        self.generator.fit(train_df, schema=resolved_schema, val_data=val_df)
        return self

    def generate(
        self,
        num_samples: int,
        *,
        seed: int | None = None,
        batch_size: int = 10_000,
        conditions: dict[str, Any] | None = None,
        target_column: str | None = None,
        class_distribution: dict[Any, float] | None = None,
        constraint_strategy: str = "none",  # "none" | "repair" | "rejection"
        output_path: str | Path | None = None,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        """Generate synthetic rows with optional conditioning, constraints, and export."""
        if not self.generator.fitted:
            raise GeneratorNotFittedError("Call fit() before generate().")

        active_seed = self.seed if seed is None else int(seed)
        t0 = time.perf_counter()

        def _raw_sample(n: int, s: int) -> pd.DataFrame:
            if class_distribution is not None:
                tgt = target_column or (
                    self.generator.schema.target_column if self.generator.schema else None
                )
                if not tgt:
                    raise ValueError(
                        "target_column is required when class_distribution is specified."
                    )
                sampler = ConditionalSampler(self.generator, self._train_reference_df)
                return sampler.sample_balanced(
                    tgt, n, seed=s, class_distribution=class_distribution
                )
            if conditions:
                sampler = ConditionalSampler(self.generator, self._train_reference_df)
                return sampler.sample(n, conditions=conditions, seed=s).data
            return self.generator.generate(num_samples=n, seed=s, batch_size=batch_size)

        strategy = constraint_strategy.lower().strip()
        constraint_info: dict[str, Any] = {}
        if strategy == "rejection" and self.constraints.rules:
            counter = {"offset": 0}

            def _batch_fn(draw_n: int) -> pd.DataFrame:
                counter["offset"] += 1
                return _raw_sample(draw_n, active_seed + counter["offset"] * 101)

            df_syn, constraint_info = self.constraints.rejection_sample(_batch_fn, num_samples)
        else:
            df_syn = _raw_sample(num_samples, active_seed)
            if strategy == "repair" and self.constraints.rules:
                df_syn, constraint_info = self.constraints.repair(df_syn, seed=active_seed)
            elif strategy not in {"none", "repair", "rejection"}:
                raise ValueError(f"Unsupported constraint_strategy: {constraint_strategy!r}")

        elapsed = max(1e-6, time.perf_counter() - t0)
        violation_report = (
            self.constraints.validate(df_syn).to_dict() if self.constraints.rules else None
        )
        self.last_generation_metadata = {
            "method": self.method,
            "num_samples": len(df_syn),
            "seed": active_seed,
            "batch_size": batch_size,
            "generation_duration_s": round(elapsed, 6),
            "rows_per_second": round(float(len(df_syn) / elapsed), 2),
            "peak_ram_mb": get_process_memory_mb(),
            "peak_vram_mb": get_cuda_peak_memory_mb(),
            "constraint_strategy": strategy,
            "constraint_info": constraint_info,
            "constraint_report": violation_report,
        }

        if output_path is not None:
            save_dataset(df_syn, output_path, overwrite=overwrite)
        return df_syn

    def save(self, destination: str | Path) -> Path:
        """Persist fitted generator, schema, transformer, and constraints safely."""
        extra = {"constraints": self.constraints.to_list()}
        return save_model(self.generator, destination, extra_metadata=extra)

    @classmethod
    def load(cls, source: str | Path, *, verify_checksums: bool = True) -> SyntheticDataGenerator:
        """Load a saved SyntheticDataGenerator bundle securely."""
        import json

        gen = load_model(source, verify_checksums=verify_checksums)
        cfg = json.loads((Path(source) / "config.json").read_text(encoding="utf-8"))
        rules_raw = cfg.get("extra_metadata", {}).get("constraints", [])
        wrapper = cls.__new__(cls)
        wrapper.method = gen.method_name
        wrapper.constraints = ConstraintValidator.from_list(rules_raw)
        wrapper.seed = gen.seed
        wrapper.device = gen.device
        wrapper.model_kwargs = gen.get_config()
        wrapper.generator = gen
        wrapper.last_generation_metadata = {}
        wrapper._train_reference_df = None
        return wrapper
