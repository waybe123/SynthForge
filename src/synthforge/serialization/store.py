"""Safe model serialization using JSON, NumPy .npz, Safetensors, and SHA-256 verification.

NOTE ON PRIVACY: Serialized generator artifacts (including Copula empirical marginals,
VAE/GAN neural weights, and transformation parameters) retain statistical information
learned from the training dataset and should be handled with appropriate access control.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from synthforge.__about__ import __version__
from synthforge.dataset.schema import DatasetSchema
from synthforge.exceptions import GeneratorNotFittedError, SerializationSecurityError
from synthforge.generators.base import BaseGenerator
from synthforge.generators.baselines import (
    BootstrapGenerator,
    CategoricalFrequencyGenerator,
    EmpiricalGenerator,
    GaussianGenerator,
    IndependentMarginalGenerator,
)
from synthforge.generators.copula import GaussianCopulaGenerator
from synthforge.generators.gan import GANGenerator
from synthforge.generators.vae import VAEGenerator
from synthforge.transforms.transformer import DataTransformer

_FORBIDDEN_EXTENSIONS = {".pkl", ".pickle", ".joblib", ".dill"}


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_directory_checksums(model_dir: str | Path) -> dict[str, str]:
    """Verify SHA-256 checksums recorded in checksums.sha256."""
    root = Path(model_dir)
    manifest_path = root / "checksums.sha256"
    if not manifest_path.exists():
        raise SerializationSecurityError(f"Missing checksums.sha256 in {root}.")

    expected: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel_name = line.split(None, 1)
        target = root / rel_name.strip()
        if not target.exists():
            raise SerializationSecurityError(f"Missing artifact file listed in checksums: {target}")
        actual = compute_sha256(target)
        if actual != digest:
            raise SerializationSecurityError(
                f"SHA-256 checksum mismatch for {rel_name}: expected {digest}, got {actual}."
            )
        expected[rel_name.strip()] = actual
    return expected


def save_model(
    generator: BaseGenerator,
    destination: str | Path,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist a fitted generator safely without pickle."""
    if not generator.fitted or generator.schema is None:
        raise GeneratorNotFittedError("Cannot save an unfitted generator.")

    out_dir = Path(destination)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[str] = []

    config_payload: dict[str, Any] = {
        "synthforge_version": __version__,
        "model_class": generator.__class__.__name__,
        "method": generator.method_name,
        "config": generator.get_config(),
        "schema": generator.schema.to_dict(),
        "training_metadata": generator.training_metadata,
        "training_history": generator.training_history,
        "extra_metadata": extra_metadata or {},
        "privacy_notice": (
            "Model artifacts encode statistical patterns from training data and are not "
            "guaranteed anonymous."
        ),
    }

    if generator.transformer is not None and generator.transformer.fitted:
        config_payload["transformer"] = generator.transformer.to_dict()

    if isinstance(generator, GaussianCopulaGenerator):
        meta, arrays = generator.export_state()
        config_payload["copula_meta"] = meta
        np.savez(out_dir / "arrays.npz", **arrays)
        artifacts.append("arrays.npz")

    elif isinstance(generator, (VAEGenerator, GANGenerator)):
        from safetensors.torch import save_file

        tensors = generator.export_tensors()
        if tensors:
            save_file(tensors, str(out_dir / "weights.safetensors"))
            artifacts.append("weights.safetensors")

    elif isinstance(generator, BootstrapGenerator):
        assert generator._train_df is not None
        generator._train_df.to_json(
            out_dir / "bootstrap_reference.json", orient="records", date_format="iso"
        )
        artifacts.append("bootstrap_reference.json")

    else:
        # Column-wise statistical baselines
        col_models = getattr(generator, "_column_models", {})
        serializable_models: dict[str, Any] = {}
        arrays: dict[str, np.ndarray] = {}
        for idx, (col, model) in enumerate(col_models.items()):
            entry = {}
            for k, v in model.items():
                if isinstance(v, np.ndarray):
                    arr_key = f"col_{idx}_{k}"
                    arrays[arr_key] = v
                    entry[f"{k}__npz_key"] = arr_key
                else:
                    entry[k] = v
            serializable_models[col] = entry
        config_payload["baseline_models"] = serializable_models
        if arrays:
            np.savez(out_dir / "arrays.npz", **arrays)
            artifacts.append("arrays.npz")

    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps(config_payload, indent=2, default=str), encoding="utf-8")
    artifacts.append("config.json")

    lines = [f"{compute_sha256(out_dir / name)}  {name}" for name in sorted(artifacts)]
    (out_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir


def load_model(source: str | Path, *, verify_checksums: bool = True) -> BaseGenerator:
    """Safely load a serialized SynthForge model directory (rejects pickle files)."""
    path = Path(source)
    if path.is_file():
        if path.suffix.lower() in _FORBIDDEN_EXTENSIONS:
            raise SerializationSecurityError(
                f"Refusing to load untrusted pickle/joblib file: {path}"
            )
        raise SerializationSecurityError(f"Expected model directory, got file: {path}")
    if not path.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {path}")

    for child in path.iterdir():
        if child.suffix.lower() in _FORBIDDEN_EXTENSIONS:
            raise SerializationSecurityError(
                f"Untrusted pickle artifact detected in model directory: {child.name}"
            )

    if verify_checksums:
        verify_directory_checksums(path)

    config_payload = json.loads((path / "config.json").read_text(encoding="utf-8"))
    method = config_payload["method"]
    cfg = config_payload["config"]
    schema = DatasetSchema.from_dict(config_payload["schema"])

    gen: BaseGenerator
    if method == "copula":
        gen = GaussianCopulaGenerator(
            shrinkage=cfg.get("shrinkage", 0.02),
            min_eigenvalue=cfg.get("min_eigenvalue", 1e-6),
            eps=cfg.get("eps", 1e-5),
            seed=cfg.get("seed", 42),
        )
        with np.load(path / "arrays.npz", allow_pickle=False) as npz:
            arrays = {k: npz[k] for k in npz.files}
        gen.schema = schema
        gen.load_state(config_payload["copula_meta"], arrays)

    elif method == "vae":
        from safetensors.torch import load_file

        gen = VAEGenerator(
            latent_dim=cfg["latent_dim"],
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
            beta=cfg["beta"],
            epochs=cfg["epochs"],
            batch_size=cfg.get("batch_size"),
            learning_rate=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
            numeric_scaler=cfg["numeric_scaler"],
            conditional_columns=cfg.get("conditional_columns"),
            use_amp=cfg.get("use_amp", False),
            device=cfg.get("device", "auto"),
            seed=cfg.get("seed", 42),
        )
        gen.schema = schema
        gen.transformer = DataTransformer.from_dict(config_payload["transformer"])
        tensors = load_file(str(path / "weights.safetensors"))
        gen.load_tensors(tensors, cond_dim=int(cfg.get("cond_dim", 0)))

    elif method == "gan":
        from safetensors.torch import load_file

        gen = GANGenerator(
            latent_dim=cfg["latent_dim"],
            generator_dims=cfg["generator_dims"],
            discriminator_dims=cfg["discriminator_dims"],
            loss_type=cfg["loss_type"],
            critic_steps=cfg["critic_steps"],
            gp_weight=cfg["gp_weight"],
            epochs=cfg["epochs"],
            batch_size=cfg.get("batch_size"),
            lr_g=cfg["lr_g"],
            lr_d=cfg["lr_d"],
            numeric_scaler=cfg["numeric_scaler"],
            conditional_columns=cfg.get("conditional_columns"),
            device=cfg.get("device", "auto"),
            seed=cfg.get("seed", 42),
        )
        gen.schema = schema
        gen.transformer = DataTransformer.from_dict(config_payload["transformer"])
        tensors = load_file(str(path / "weights.safetensors"))
        gen.load_tensors(tensors, cond_dim=int(cfg.get("cond_dim", 0)))

    elif method == "bootstrap":
        import pandas as pd

        gen = BootstrapGenerator(seed=cfg.get("seed", 42))
        gen.schema = schema
        gen._train_df = pd.read_json(path / "bootstrap_reference.json")
        gen.fitted = True

    else:
        baseline_map = {
            "independent": IndependentMarginalGenerator,
            "empirical": EmpiricalGenerator,
            "gaussian": GaussianGenerator,
            "categorical_frequency": CategoricalFrequencyGenerator,
        }
        if method not in baseline_map:
            raise SerializationSecurityError(f"Unknown generator method: {method!r}")
        gen = baseline_map[method](seed=cfg.get("seed", 42))
        gen.schema = schema
        arrays = {}
        npz_path = path / "arrays.npz"
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as npz:
                arrays = {k: npz[k] for k in npz.files}
        restored_models: dict[str, Any] = {}
        for col, model_entry in config_payload["baseline_models"].items():
            restored = {}
            for k, v in model_entry.items():
                if k.endswith("__npz_key"):
                    restored[k[:-9]] = arrays[v]
                else:
                    restored[k] = v
            restored_models[col] = restored
        gen._column_models = restored_models  # type: ignore[attr-defined]
        gen.fitted = True

    gen.training_metadata = config_payload.get("training_metadata", {})
    gen.training_history = config_payload.get("training_history", [])
    return gen
