"""Abstract base contract for all SynthForge generative models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from synthforge.dataset.schema import DatasetSchema
from synthforge.exceptions import GeneratorNotFittedError
from synthforge.transforms.transformer import DataTransformer


class BaseGenerator(ABC):
    """Base interface shared by statistical, copula, and neural generators."""

    method_name: str = "base"
    supports_native_conditioning: bool = False
    is_bootstrap: bool = False

    def __init__(self, *, seed: int = 42, device: str = "cpu") -> None:
        self.seed = seed
        self.device = device
        self.fitted: bool = False
        self.schema: DatasetSchema | None = None
        self.transformer: DataTransformer | None = None
        self.training_history: list[dict[str, float]] = []
        self.training_metadata: dict[str, Any] = {}

    @abstractmethod
    def fit(
        self,
        data: pd.DataFrame,
        *,
        schema: DatasetSchema | None = None,
        val_data: pd.DataFrame | None = None,
    ) -> BaseGenerator:
        """Fit the generative model strictly on training data."""

    @abstractmethod
    def _generate_batch(
        self,
        num_samples: int,
        *,
        rng: np.random.Generator,
        conditions: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Generate a single bounded batch of synthetic rows."""

    def generate(
        self,
        num_samples: int,
        *,
        seed: int | None = None,
        batch_size: int = 10_000,
        conditions: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Generate synthetic rows in memory-bounded chunks."""
        if not self.fitted:
            raise GeneratorNotFittedError(
                f"{self.__class__.__name__} must be fitted before calling generate()."
            )
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        active_seed = self.seed if seed is None else int(seed)
        rng = np.random.default_rng(active_seed)
        chunks: list[pd.DataFrame] = []
        remaining = num_samples
        while remaining > 0:
            step = min(remaining, batch_size)
            chunk = self._generate_batch(step, rng=rng, conditions=conditions)
            chunks.append(chunk)
            remaining -= step

        result = pd.concat(chunks, ignore_index=True)
        # Ensure sequential identifiers remain globally unique across chunks
        if self.schema is not None:
            for col in self.schema.identifier_columns:
                spec = self.schema.columns[col]
                if spec.identifier_strategy == "sequential":
                    result[col] = np.arange(1, len(result) + 1, dtype=np.int64)
        return result

    def parameter_count(self) -> int:
        """Return total learnable/stored model parameter count."""
        return 0

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable model configuration."""
        return {
            "method_name": self.method_name,
            "seed": self.seed,
            "device": self.device,
        }

    def unload(self) -> None:
        """Release heavy runtime buffers if applicable."""
        return None
