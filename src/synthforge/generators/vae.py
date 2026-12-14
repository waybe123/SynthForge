"""Variational Autoencoder (VAE / CVAE) generator for mixed-type tabular data."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthforge.dataset.schema import DatasetSchema
from synthforge.exceptions import ConditionalSamplingError, DependencyMissingError
from synthforge.generators.base import BaseGenerator
from synthforge.hardware import (
    get_cuda_peak_memory_mb,
    get_process_memory_mb,
    is_torch_available,
    recommend_batch_size,
    release_memory,
    reset_cuda_peak_memory,
    resolve_device,
)
from synthforge.transforms.transformer import DataTransformer, FeatureSlice


def _require_torch() -> Any:
    if not is_torch_available():
        raise DependencyMissingError(
            "PyTorch is required for VAEGenerator. Install with `pip install synthforge[neural]`."
        )
    import torch

    return torch


def _build_mlp(
    in_dim: int,
    hidden_dims: list[int],
    out_dim: int | None = None,
    dropout: float = 0.1,
) -> Any:
    import torch.nn as nn

    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.SiLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        cur = h
    if out_dim is not None:
        layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class VAEGenerator(BaseGenerator):
    """Tabular Variational Autoencoder with mixed-type heads and optional conditioning."""

    method_name = "vae"

    def __init__(
        self,
        *,
        latent_dim: int = 32,
        hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        dropout: float = 0.1,
        beta: float = 0.5,
        epochs: int = 40,
        batch_size: int | None = None,
        learning_rate: float = 2e-3,
        weight_decay: float = 1e-4,
        numeric_scaler: str = "standard",
        conditional_columns: list[str] | None = None,
        use_amp: bool = False,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        super().__init__(seed=seed, device=device)
        self.latent_dim = int(latent_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.dropout = float(dropout)
        self.beta = float(beta)
        self.epochs = int(epochs)
        self.batch_size = batch_size
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.numeric_scaler = numeric_scaler
        self.conditional_columns = list(conditional_columns or [])
        self.use_amp = bool(use_amp)

        self.supports_native_conditioning = len(self.conditional_columns) > 0
        self._model: Any = None
        self._cond_dim: int = 0
        self._cond_slices: list[FeatureSlice] = []
        self._cond_probs: list[tuple[np.ndarray, int, int]] = []
        self._train_cond_matrix: np.ndarray | None = None
        self._resolved_device: str = "cpu"

    def _build_network(self, input_dim: int, cond_dim: int) -> Any:
        torch = _require_torch()
        import torch.nn as nn

        latent_dim = self.latent_dim
        hidden_dims = self.hidden_dims
        dropout = self.dropout

        class TabularVAE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = _build_mlp(input_dim + cond_dim, hidden_dims, dropout=dropout)
                enc_out = hidden_dims[-1] if hidden_dims else (input_dim + cond_dim)
                self.fc_mu = nn.Linear(enc_out, latent_dim)
                self.fc_logvar = nn.Linear(enc_out, latent_dim)
                dec_hidden = list(reversed(hidden_dims))
                self.decoder = _build_mlp(
                    latent_dim + cond_dim, dec_hidden, out_dim=input_dim, dropout=dropout
                )

            def encode(self, x: torch.Tensor, c: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
                inp = torch.cat([x, c], dim=1) if (c is not None and c.shape[1] > 0) else x
                h = self.encoder(inp)
                return self.fc_mu(h), torch.clamp(self.fc_logvar(h), min=-10.0, max=10.0)

            @staticmethod
            def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
                std = torch.exp(0.5 * logvar)
                eps = torch.randn_like(std)
                return mu + eps * std

            def decode(self, z: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
                inp = torch.cat([z, c], dim=1) if (c is not None and c.shape[1] > 0) else z
                return self.decoder(inp)

            def forward(
                self, x: torch.Tensor, c: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                mu, logvar = self.encode(x, c)
                z = self.reparameterize(mu, logvar)
                recon = self.decode(z, c)
                return recon, mu, logvar

        return TabularVAE()

    def _prepare_conditioning(self, matrix: np.ndarray) -> np.ndarray | None:
        assert self.transformer is not None
        if not self.conditional_columns:
            self._cond_dim = 0
            self._cond_slices = []
            return None
        cond_set = set(self.conditional_columns)
        self._cond_slices = [
            sl
            for sl in self.transformer.feature_slices
            if sl.column in cond_set and sl.kind != "missing_indicator"
        ]
        if not self._cond_slices:
            self._cond_dim = 0
            return None
        parts = [matrix[:, sl.start : sl.end] for sl in self._cond_slices]
        cond_mat = np.hstack(parts).astype(np.float32)
        self._cond_dim = int(cond_mat.shape[1])
        self._train_cond_matrix = cond_mat
        return cond_mat

    def _compute_loss(
        self,
        recon_logits: Any,
        target: Any,
        mu: Any,
        logvar: Any,
        beta_weight: float,
    ) -> tuple[Any, float, float, float]:
        torch = _require_torch()
        import torch.nn.functional as F

        assert self.transformer is not None
        num_loss = torch.tensor(0.0, device=target.device)
        cat_loss = torch.tensor(0.0, device=target.device)
        num_terms = 0
        cat_terms = 0

        for sl in self.transformer.feature_slices:
            pred_slice = recon_logits[:, sl.start : sl.end]
            true_slice = target[:, sl.start : sl.end]
            if sl.kind in {"numeric", "datetime", "ordinal"}:
                num_loss = num_loss + F.mse_loss(pred_slice, true_slice)
                num_terms += 1
            elif sl.kind == "onehot":
                target_idx = torch.argmax(true_slice, dim=1)
                cat_loss = cat_loss + F.cross_entropy(pred_slice, target_idx)
                cat_terms += 1
            elif sl.kind == "missing_indicator":
                cat_loss = cat_loss + F.binary_cross_entropy_with_logits(pred_slice, true_slice)
                cat_terms += 1

        if num_terms > 0:
            num_loss = num_loss / num_terms
        if cat_terms > 0:
            cat_loss = cat_loss / cat_terms

        kl = -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        total = num_loss + cat_loss + beta_weight * kl
        return total, float(num_loss.item()), float(cat_loss.item()), float(kl.item())

    def fit(
        self,
        data: pd.DataFrame,
        *,
        schema: DatasetSchema | None = None,
        val_data: pd.DataFrame | None = None,
        checkpoint_dir: str | Path | None = None,
        resume_from_checkpoint: str | Path | None = None,
    ) -> VAEGenerator:
        torch = _require_torch()
        from torch.utils.data import DataLoader, TensorDataset

        start_time = time.perf_counter()
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.schema = schema or DatasetSchema.infer(data)
        self.schema.validate(data, strict=False)
        self.transformer = DataTransformer(
            numeric_scaler=self.numeric_scaler,
            categorical_encoding="onehot",
            add_missing_indicators=True,
            seed=self.seed,
        )
        x_train = self.transformer.fit_transform(data, schema=self.schema)
        cond_train = self._prepare_conditioning(x_train)

        x_val = None
        cond_val = None
        if val_data is not None and not val_data.empty:
            x_val = self.transformer.transform(val_data)
            if self._cond_slices:
                cond_val = np.hstack(
                    [x_val[:, sl.start : sl.end] for sl in self._cond_slices]
                ).astype(np.float32)

        self._resolved_device = resolve_device(self.device)
        device = torch.device(self._resolved_device)
        reset_cuda_peak_memory()

        self._model = self._build_network(self.transformer.output_dim, self._cond_dim).to(device)
        optimizer = torch.optim.AdamW(
            self._model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.epochs)
        )

        start_epoch = 0
        self.training_history = []
        if resume_from_checkpoint is not None:
            ckpt = torch.load(Path(resume_from_checkpoint), map_location=device, weights_only=True)
            self._model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_epoch = int(ckpt.get("epoch", 0))

        eff_batch = recommend_batch_size(
            len(data), self.transformer.output_dim, self._resolved_device, self.batch_size
        )

        # Retry with halved batch size if CUDA OOM occurs
        while True:
            try:
                self._train_loop(
                    torch=torch,
                    DataLoader=DataLoader,
                    TensorDataset=TensorDataset,
                    x_train=x_train,
                    cond_train=cond_train,
                    x_val=x_val,
                    cond_val=cond_val,
                    batch_size=eff_batch,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device=device,
                    start_epoch=start_epoch,
                    checkpoint_dir=checkpoint_dir,
                )
                break
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and eff_batch > 16:
                    release_memory()
                    eff_batch = max(16, eff_batch // 2)
                    continue
                raise

        duration = time.perf_counter() - start_time
        self.training_metadata = {
            "method": self.method_name,
            "train_rows": len(data),
            "feature_dim": self.transformer.output_dim,
            "cond_dim": self._cond_dim,
            "latent_dim": self.latent_dim,
            "epochs": self.epochs,
            "batch_size": eff_batch,
            "device": self._resolved_device,
            "parameter_count": self.parameter_count(),
            "training_duration_s": round(duration, 4),
            "peak_ram_mb": get_process_memory_mb(),
            "peak_vram_mb": get_cuda_peak_memory_mb(),
        }
        self.fitted = True
        return self

    def _train_loop(
        self,
        *,
        torch: Any,
        DataLoader: Any,
        TensorDataset: Any,
        x_train: np.ndarray,
        cond_train: np.ndarray | None,
        x_val: np.ndarray | None,
        cond_val: np.ndarray | None,
        batch_size: int,
        optimizer: Any,
        scheduler: Any,
        device: Any,
        start_epoch: int,
        checkpoint_dir: str | Path | None,
    ) -> None:
        t_x = torch.from_numpy(x_train)
        if cond_train is not None:
            t_c = torch.from_numpy(cond_train)
            ds = TensorDataset(t_x, t_c)
        else:
            ds = TensorDataset(t_x)
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

        use_amp = self.use_amp and self._resolved_device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        warmup_epochs = max(1, min(5, self.epochs // 4))

        for epoch in range(start_epoch, self.epochs):
            self._model.train()
            ep_total = 0.0
            ep_num = 0.0
            ep_cat = 0.0
            ep_kl = 0.0
            n_batches = 0
            beta_w = self.beta * min(1.0, float(epoch + 1) / float(warmup_epochs))

            for batch in loader:
                bx = batch[0].to(device)
                bc = batch[1].to(device) if len(batch) > 1 else None
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    recon, mu, logvar = self._model(bx, bc)
                    loss, l_num, l_cat, l_kl = self._compute_loss(recon, bx, mu, logvar, beta_w)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()

                ep_total += float(loss.item())
                ep_num += l_num
                ep_cat += l_cat
                ep_kl += l_kl
                n_batches += 1

            scheduler.step()
            row: dict[str, float] = {
                "epoch": float(epoch + 1),
                "loss": round(ep_total / max(1, n_batches), 6),
                "num_recon_loss": round(ep_num / max(1, n_batches), 6),
                "cat_recon_loss": round(ep_cat / max(1, n_batches), 6),
                "kl_loss": round(ep_kl / max(1, n_batches), 6),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }

            if x_val is not None:
                self._model.eval()
                with torch.no_grad():
                    vx = torch.from_numpy(x_val).to(device)
                    vc = torch.from_numpy(cond_val).to(device) if cond_val is not None else None
                    v_recon, v_mu, v_logvar = self._model(vx, vc)
                    v_loss, _, _, _ = self._compute_loss(v_recon, vx, v_mu, v_logvar, self.beta)
                    row["val_loss"] = round(float(v_loss.item()), 6)

            self.training_history.append(row)

            if checkpoint_dir is not None and (epoch + 1 == self.epochs or (epoch + 1) % 10 == 0):
                cdir = Path(checkpoint_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state": self._model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                    },
                    cdir / f"vae_epoch_{epoch + 1}.pt",
                )

    def _build_condition_tensor(
        self,
        num_samples: int,
        *,
        rng: np.random.Generator,
        conditions: dict[str, Any] | None,
    ) -> np.ndarray | None:
        if self._cond_dim == 0:
            return None
        assert self.transformer is not None
        assert self._train_cond_matrix is not None

        if not conditions:
            idx = rng.integers(0, len(self._train_cond_matrix), size=num_samples)
            return self._train_cond_matrix[idx].copy()

        # Validate condition keys and values against training schema
        cond_df = pd.DataFrame({c: [None] * num_samples for c in self.transformer.schema.column_order})  # type: ignore[union-attr]
        for col, val in conditions.items():
            if col not in self.conditional_columns:
                raise ConditionalSamplingError(
                    f"Column {col!r} is not configured in conditional_columns={self.conditional_columns}."
                )
            spec = self.transformer.schema.columns[col]  # type: ignore[union-attr]
            if spec.categories is not None and str(val) not in {str(c) for c in spec.categories}:
                raise ConditionalSamplingError(
                    f"Condition value {val!r} for column {col!r} was not seen in training categories."
                )
            cond_df[col] = val

        # Fill unspecified conditional columns from empirical training rows
        full_transformed = self.transformer.transform(cond_df)
        parts: list[np.ndarray] = []
        rand_idx = rng.integers(0, len(self._train_cond_matrix), size=num_samples)
        cursor = 0
        for sl in self._cond_slices:
            width = sl.end - sl.start
            if sl.column in conditions:
                parts.append(full_transformed[:, sl.start : sl.end])
            else:
                parts.append(self._train_cond_matrix[rand_idx, cursor : cursor + width])
            cursor += width
        return np.hstack(parts).astype(np.float32)

    def _generate_batch(
        self,
        num_samples: int,
        *,
        rng: np.random.Generator,
        conditions: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        torch = _require_torch()
        assert self.transformer is not None and self._model is not None

        device = torch.device(self._resolved_device)
        self._model.eval()
        z_np = rng.standard_normal(size=(num_samples, self.latent_dim)).astype(np.float32)
        c_np = self._build_condition_tensor(num_samples, rng=rng, conditions=conditions)

        with torch.no_grad():
            z_t = torch.from_numpy(z_np).to(device)
            c_t = torch.from_numpy(c_np).to(device) if c_np is not None else None
            logits = self._model.decode(z_t, c_t).detach().cpu().numpy()

        # Convert raw logits for categorical/missing blocks into probabilities / discrete samples
        decoded = logits.copy()
        for sl in self.transformer.feature_slices:
            block = decoded[:, sl.start : sl.end]
            if sl.kind == "onehot":
                shifted = block - np.max(block, axis=1, keepdims=True)
                probs = np.exp(shifted)
                probs /= np.sum(probs, axis=1, keepdims=True)
                # Sample multinomial categories cleanly so diversity matches distribution
                sampled_onehot = np.zeros_like(probs)
                for r in range(num_samples):
                    choice = rng.choice(probs.shape[1], p=probs[r])
                    sampled_onehot[r, choice] = 1.0
                decoded[:, sl.start : sl.end] = sampled_onehot
            elif sl.kind == "missing_indicator":
                probs = 1.0 / (1.0 + np.exp(-np.clip(block, -20.0, 20.0)))
                decoded[:, sl.start : sl.end] = (rng.random(probs.shape) < probs).astype(np.float32)

        df_out = self.transformer.inverse_transform(
            decoded, seed=int(rng.integers(0, 2**31 - 1))
        )
        # Preserve exact conditioned values when user requested explicit conditional sampling
        if conditions:
            for col, val in conditions.items():
                if col in df_out.columns:
                    df_out[col] = val
        return df_out

    def parameter_count(self) -> int:
        if self._model is None:
            return 0
        return int(sum(p.numel() for p in self._model.parameters()))

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "latent_dim": self.latent_dim,
                "hidden_dims": self.hidden_dims,
                "dropout": self.dropout,
                "beta": self.beta,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "numeric_scaler": self.numeric_scaler,
                "conditional_columns": self.conditional_columns,
                "use_amp": self.use_amp,
                "cond_dim": self._cond_dim,
                "resolved_device": self._resolved_device,
            }
        )
        return cfg

    def export_tensors(self) -> dict[str, Any]:
        """Export model weights as CPU tensors for safetensors persistence."""
        if self._model is None:
            return {}
        tensors = {k: v.detach().cpu().contiguous() for k, v in self._model.state_dict().items()}
        if self._train_cond_matrix is not None:
            torch = _require_torch()
            tensors["_train_cond_matrix"] = torch.from_numpy(self._train_cond_matrix)
        return tensors

    def load_tensors(self, tensors: dict[str, Any], cond_dim: int = 0) -> None:
        """Restore VAE weights from safetensors tensors."""
        torch = _require_torch()
        assert self.transformer is not None
        self._cond_dim = cond_dim
        if self.conditional_columns:
            cond_set = set(self.conditional_columns)
            self._cond_slices = [
                sl
                for sl in self.transformer.feature_slices
                if sl.column in cond_set and sl.kind != "missing_indicator"
            ]
        self._resolved_device = resolve_device(self.device)
        device = torch.device(self._resolved_device)
        self._model = self._build_network(self.transformer.output_dim, self._cond_dim).to(device)
        model_state = {k: v for k, v in tensors.items() if k != "_train_cond_matrix"}
        self._model.load_state_dict(model_state)
        if "_train_cond_matrix" in tensors:
            self._train_cond_matrix = tensors["_train_cond_matrix"].cpu().numpy()
        self.fitted = True

    def unload(self) -> None:
        self._model = None
        release_memory()
