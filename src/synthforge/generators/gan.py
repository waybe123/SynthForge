"""Generative Adversarial Network (GAN / WGAN-GP / CGAN) for tabular data."""

from __future__ import annotations

import time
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
            "PyTorch is required for GANGenerator. Install with `pip install synthforge[neural]`."
        )
    import torch

    return torch


class GANGenerator(BaseGenerator):
    """Tabular GAN supporting WGAN-GP and standard BCE GAN with mode-collapse diagnostics."""

    method_name = "gan"

    def __init__(
        self,
        *,
        latent_dim: int = 64,
        generator_dims: tuple[int, ...] | list[int] = (128, 128),
        discriminator_dims: tuple[int, ...] | list[int] = (128, 128),
        loss_type: str = "wgan_gp",
        critic_steps: int = 3,
        gp_weight: float = 10.0,
        epochs: int = 60,
        batch_size: int | None = None,
        lr_g: float = 2e-4,
        lr_d: float = 2e-4,
        numeric_scaler: str = "standard",
        conditional_columns: list[str] | None = None,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        if loss_type not in {"wgan_gp", "bce"}:
            raise ValueError(f"Unsupported GAN loss_type: {loss_type!r}. Use 'wgan_gp' or 'bce'.")
        super().__init__(seed=seed, device=device)
        self.latent_dim = int(latent_dim)
        self.generator_dims = [int(h) for h in generator_dims]
        self.discriminator_dims = [int(h) for h in discriminator_dims]
        self.loss_type = loss_type
        self.critic_steps = max(1, int(critic_steps))
        self.gp_weight = float(gp_weight)
        self.epochs = int(epochs)
        self.batch_size = batch_size
        self.lr_g = float(lr_g)
        self.lr_d = float(lr_d)
        self.numeric_scaler = numeric_scaler
        self.conditional_columns = list(conditional_columns or [])
        self.supports_native_conditioning = len(self.conditional_columns) > 0

        self._generator: Any = None
        self._discriminator: Any = None
        self._cond_dim: int = 0
        self._cond_slices: list[FeatureSlice] = []
        self._train_cond_matrix: np.ndarray | None = None
        self._resolved_device: str = "cpu"
        self._real_feature_std: np.ndarray | None = None

    def _build_networks(self, data_dim: int, cond_dim: int) -> tuple[Any, Any]:
        _require_torch()
        import torch
        import torch.nn as nn

        g_dims = self.generator_dims
        d_dims = self.discriminator_dims
        latent_dim = self.latent_dim

        g_layers: list[nn.Module] = []
        cur = latent_dim + cond_dim
        for h in g_dims:
            g_layers.append(nn.Linear(cur, h))
            g_layers.append(nn.BatchNorm1d(h))
            g_layers.append(nn.LeakyReLU(0.2))
            cur = h
        g_layers.append(nn.Linear(cur, data_dim))
        gen_net = nn.Sequential(*g_layers)

        d_layers: list[nn.Module] = []
        cur_d = data_dim + cond_dim
        for h in d_dims:
            d_layers.append(nn.Linear(cur_d, h))
            d_layers.append(nn.LeakyReLU(0.2))
            d_layers.append(nn.Dropout(0.15))
            cur_d = h
        d_layers.append(nn.Linear(cur_d, 1))
        disc_net = nn.Sequential(*d_layers)

        class TabularGeneratorNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = gen_net

            def forward(self, z: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
                inp = torch.cat([z, c], dim=1) if (c is not None and c.shape[1] > 0) else z
                return self.net(inp)

        class TabularDiscriminatorNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = disc_net

            def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
                inp = torch.cat([x, c], dim=1) if (c is not None and c.shape[1] > 0) else x
                return self.net(inp)

        return TabularGeneratorNet(), TabularDiscriminatorNet()

    def _apply_output_activations(self, raw: Any, *, gumbel: bool = True) -> Any:
        torch = _require_torch()
        import torch.nn.functional as F

        assert self.transformer is not None
        activated_parts: list[Any] = []
        for sl in self.transformer.feature_slices:
            block = raw[:, sl.start : sl.end]
            if sl.kind == "onehot":
                if gumbel:
                    activated_parts.append(F.gumbel_softmax(block, tau=0.6, hard=False, dim=1))
                else:
                    activated_parts.append(F.softmax(block, dim=1))
            elif sl.kind == "missing_indicator":
                activated_parts.append(torch.sigmoid(block))
            else:
                activated_parts.append(block)
        return torch.cat(activated_parts, dim=1)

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
        cond_mat = np.hstack([matrix[:, sl.start : sl.end] for sl in self._cond_slices]).astype(
            np.float32
        )
        self._cond_dim = int(cond_mat.shape[1])
        self._train_cond_matrix = cond_mat
        return cond_mat

    def _gradient_penalty(self, real_x: Any, fake_x: Any, cond: Any | None) -> Any:
        torch = _require_torch()
        alpha = torch.rand(real_x.size(0), 1, device=real_x.device)
        interp = (alpha * real_x + (1.0 - alpha) * fake_x).requires_grad_(True)
        d_interp = self._discriminator(interp, cond)
        grads = torch.autograd.grad(
            outputs=d_interp,
            inputs=interp,
            grad_outputs=torch.ones_like(d_interp),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        grads = grads.view(grads.size(0), -1)
        grad_norm = grads.norm(2, dim=1)
        return ((grad_norm - 1.0) ** 2).mean()

    def _grad_norm(self, module: Any) -> float:
        total = 0.0
        for p in module.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().pow(2).sum().item())
        return float(np.sqrt(total))

    def fit(
        self,
        data: pd.DataFrame,
        *,
        schema: DatasetSchema | None = None,
        val_data: pd.DataFrame | None = None,
    ) -> GANGenerator:
        torch = _require_torch()
        import torch.nn.functional as F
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
        self._real_feature_std = np.std(x_train, axis=0)
        cond_train = self._prepare_conditioning(x_train)

        self._resolved_device = resolve_device(self.device)
        device = torch.device(self._resolved_device)
        reset_cuda_peak_memory()

        self._generator, self._discriminator = self._build_networks(
            self.transformer.output_dim, self._cond_dim
        )
        self._generator.to(device)
        self._discriminator.to(device)

        betas = (0.5, 0.9) if self.loss_type == "wgan_gp" else (0.5, 0.999)
        opt_g = torch.optim.Adam(self._generator.parameters(), lr=self.lr_g, betas=betas)
        opt_d = torch.optim.Adam(self._discriminator.parameters(), lr=self.lr_d, betas=betas)

        eff_batch = recommend_batch_size(
            len(data), self.transformer.output_dim, self._resolved_device, self.batch_size
        )
        # Ensure batch size >= 2 for BatchNorm1d
        eff_batch = max(2, eff_batch)

        t_x = torch.from_numpy(x_train)
        ds = (
            TensorDataset(t_x, torch.from_numpy(cond_train))
            if cond_train is not None
            else TensorDataset(t_x)
        )
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=eff_batch, shuffle=True, drop_last=len(ds) > eff_batch, generator=gen)

        self.training_history = []
        for epoch in range(self.epochs):
            ep_start = time.perf_counter()
            self._generator.train()
            self._discriminator.train()

            d_losses: list[float] = []
            g_losses: list[float] = []
            gp_vals: list[float] = []
            d_grad_norms: list[float] = []
            g_grad_norms: list[float] = []

            for step_idx, batch in enumerate(loader):
                real_x = batch[0].to(device)
                cond_b = batch[1].to(device) if len(batch) > 1 else None
                bs = real_x.size(0)
                if bs < 2:
                    continue

                # 1. Train Discriminator / Critic
                opt_d.zero_grad(set_to_none=True)
                z = torch.randn(bs, self.latent_dim, device=device)
                fake_raw = self._generator(z, cond_b)
                fake_x = self._apply_output_activations(fake_raw, gumbel=True).detach()

                d_real = self._discriminator(real_x, cond_b)
                d_fake = self._discriminator(fake_x, cond_b)

                if self.loss_type == "wgan_gp":
                    gp = self._gradient_penalty(real_x, fake_x, cond_b)
                    d_loss = d_fake.mean() - d_real.mean() + self.gp_weight * gp
                    gp_vals.append(float(gp.item()))
                else:
                    real_lbl = torch.ones_like(d_real) * 0.9
                    fake_lbl = torch.zeros_like(d_fake)
                    d_loss = F.binary_cross_entropy_with_logits(
                        d_real, real_lbl
                    ) + F.binary_cross_entropy_with_logits(d_fake, fake_lbl)

                d_loss.backward()
                d_grad_norms.append(self._grad_norm(self._discriminator))
                opt_d.step()
                d_losses.append(float(d_loss.item()))

                # 2. Train Generator every critic_steps
                if (step_idx + 1) % self.critic_steps == 0 or (step_idx + 1) == len(loader):
                    opt_g.zero_grad(set_to_none=True)
                    z_g = torch.randn(bs, self.latent_dim, device=device)
                    gen_raw = self._generator(z_g, cond_b)
                    gen_x = self._apply_output_activations(gen_raw, gumbel=True)
                    d_gen = self._discriminator(gen_x, cond_b)

                    if self.loss_type == "wgan_gp":
                        g_loss = -d_gen.mean()
                    else:
                        g_loss = F.binary_cross_entropy_with_logits(
                            d_gen, torch.ones_like(d_gen)
                        )

                    # Auxiliary condition alignment loss for Conditional GAN
                    if cond_b is not None and self._cond_slices:
                        cond_pred = torch.cat(
                            [gen_x[:, sl.start : sl.end] for sl in self._cond_slices], dim=1
                        )
                        g_loss = g_loss + 2.0 * F.mse_loss(cond_pred, cond_b)

                    g_loss.backward()
                    g_grad_norms.append(self._grad_norm(self._generator))
                    opt_g.step()
                    g_losses.append(float(g_loss.item()))

            diversity = self._estimate_batch_diversity(device)
            self.training_history.append(
                {
                    "epoch": float(epoch + 1),
                    "g_loss": round(float(np.mean(g_losses)) if g_losses else 0.0, 6),
                    "d_loss": round(float(np.mean(d_losses)) if d_losses else 0.0, 6),
                    "gradient_penalty": round(float(np.mean(gp_vals)) if gp_vals else 0.0, 6),
                    "grad_norm_g": round(float(np.mean(g_grad_norms)) if g_grad_norms else 0.0, 6),
                    "grad_norm_d": round(float(np.mean(d_grad_norms)) if d_grad_norms else 0.0, 6),
                    "sample_diversity": round(diversity, 6),
                    "epoch_duration_s": round(time.perf_counter() - ep_start, 4),
                }
            )

        duration = time.perf_counter() - start_time
        self.training_metadata = {
            "method": self.method_name,
            "loss_type": self.loss_type,
            "train_rows": len(data),
            "feature_dim": self.transformer.output_dim,
            "cond_dim": self._cond_dim,
            "latent_dim": self.latent_dim,
            "epochs": self.epochs,
            "batch_size": eff_batch,
            "critic_steps": self.critic_steps,
            "device": self._resolved_device,
            "parameter_count": self.parameter_count(),
            "training_duration_s": round(duration, 4),
            "peak_ram_mb": get_process_memory_mb(),
            "peak_vram_mb": get_cuda_peak_memory_mb(),
            "note": (
                "Adversarial loss values do not directly measure synthetic data fidelity; "
                "use statistical quality and downstream utility evaluators."
            ),
        }
        self.fitted = True
        return self

    def _estimate_batch_diversity(self, device: Any, n_probe: int = 128) -> float:
        torch = _require_torch()
        self._generator.eval()
        with torch.no_grad():
            z = torch.randn(n_probe, self.latent_dim, device=device)
            c = None
            if self._train_cond_matrix is not None and len(self._train_cond_matrix) > 0:
                idx = np.random.default_rng(self.seed).integers(
                    0, len(self._train_cond_matrix), size=n_probe
                )
                c = torch.from_numpy(self._train_cond_matrix[idx]).to(device)
            samples = self._apply_output_activations(self._generator(z, c), gumbel=False)
            arr = samples.detach().cpu().numpy()
        self._generator.train()
        # Mean per-dimension standard deviation as lightweight diversity indicator
        return float(np.mean(np.std(arr, axis=0)))

    def diagnose_mode_collapse(
        self, synthetic_df: pd.DataFrame, real_df: pd.DataFrame
    ) -> dict[str, Any]:
        """Evaluate potential mode collapse via variance ratios and category coverage."""
        assert self.schema is not None
        num_ratios: dict[str, float] = {}
        cat_coverage: dict[str, float] = {}
        collapsed_columns: list[str] = []

        for col in self.schema.numeric_columns:
            r_std = float(pd.to_numeric(real_df[col], errors="coerce").std(ddof=0) or 0.0)
            s_std = float(pd.to_numeric(synthetic_df[col], errors="coerce").std(ddof=0) or 0.0)
            ratio = s_std / max(r_std, 1e-8)
            num_ratios[col] = round(ratio, 4)
            if ratio < 0.25:
                collapsed_columns.append(col)

        for col in self.schema.categorical_columns:
            r_cats = set(real_df[col].dropna().astype(str).unique())
            s_cats = set(synthetic_df[col].dropna().astype(str).unique())
            cov = len(r_cats & s_cats) / max(1, len(r_cats))
            cat_coverage[col] = round(cov, 4)
            if cov < 0.5:
                collapsed_columns.append(col)

        return {
            "mode_collapse_detected": len(collapsed_columns) > 0,
            "collapsed_columns": collapsed_columns,
            "numeric_std_ratios": num_ratios,
            "categorical_coverage": cat_coverage,
        }

    def _build_condition_tensor(
        self,
        num_samples: int,
        *,
        rng: np.random.Generator,
        conditions: dict[str, Any] | None,
    ) -> np.ndarray | None:
        if self._cond_dim == 0:
            return None
        assert self.transformer is not None and self._train_cond_matrix is not None

        if not conditions:
            idx = rng.integers(0, len(self._train_cond_matrix), size=num_samples)
            return self._train_cond_matrix[idx].copy()

        cond_df = pd.DataFrame(
            {c: [None] * num_samples for c in self.transformer.schema.column_order}  # type: ignore[union-attr]
        )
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
        assert self.transformer is not None and self._generator is not None

        device = torch.device(self._resolved_device)
        self._generator.eval()
        z_np = rng.standard_normal(size=(num_samples, self.latent_dim)).astype(np.float32)
        c_np = self._build_condition_tensor(num_samples, rng=rng, conditions=conditions)

        with torch.no_grad():
            z_t = torch.from_numpy(z_np).to(device)
            c_t = torch.from_numpy(c_np).to(device) if c_np is not None else None
            out = self._apply_output_activations(self._generator(z_t, c_t), gumbel=False)
            decoded = out.detach().cpu().numpy()

        for sl in self.transformer.feature_slices:
            block = decoded[:, sl.start : sl.end]
            if sl.kind == "onehot":
                probs = np.clip(block, 1e-8, 1.0)
                probs /= np.sum(probs, axis=1, keepdims=True)
                sampled_onehot = np.zeros_like(probs)
                for r in range(num_samples):
                    choice = rng.choice(probs.shape[1], p=probs[r])
                    sampled_onehot[r, choice] = 1.0
                decoded[:, sl.start : sl.end] = sampled_onehot
            elif sl.kind == "missing_indicator":
                decoded[:, sl.start : sl.end] = (rng.random(block.shape) < block).astype(np.float32)

        df_out = self.transformer.inverse_transform(
            decoded, seed=int(rng.integers(0, 2**31 - 1))
        )
        if conditions:
            for col, val in conditions.items():
                if col in df_out.columns:
                    df_out[col] = val
        return df_out

    def parameter_count(self) -> int:
        total = 0
        if self._generator is not None:
            total += sum(p.numel() for p in self._generator.parameters())
        if self._discriminator is not None:
            total += sum(p.numel() for p in self._discriminator.parameters())
        return int(total)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "latent_dim": self.latent_dim,
                "generator_dims": self.generator_dims,
                "discriminator_dims": self.discriminator_dims,
                "loss_type": self.loss_type,
                "critic_steps": self.critic_steps,
                "gp_weight": self.gp_weight,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "lr_g": self.lr_g,
                "lr_d": self.lr_d,
                "numeric_scaler": self.numeric_scaler,
                "conditional_columns": self.conditional_columns,
                "cond_dim": self._cond_dim,
                "resolved_device": self._resolved_device,
            }
        )
        return cfg

    def export_tensors(self) -> dict[str, Any]:
        tensors: dict[str, Any] = {}
        if self._generator is not None:
            for k, v in self._generator.state_dict().items():
                tensors[f"gen.{k}"] = v.detach().cpu().contiguous()
        if self._discriminator is not None:
            for k, v in self._discriminator.state_dict().items():
                tensors[f"disc.{k}"] = v.detach().cpu().contiguous()
        if self._train_cond_matrix is not None:
            torch = _require_torch()
            tensors["_train_cond_matrix"] = torch.from_numpy(self._train_cond_matrix)
        return tensors

    def load_tensors(self, tensors: dict[str, Any], cond_dim: int = 0) -> None:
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
        self._generator, self._discriminator = self._build_networks(
            self.transformer.output_dim, self._cond_dim
        )
        gen_state = {k[4:]: v for k, v in tensors.items() if k.startswith("gen.")}
        disc_state = {k[5:]: v for k, v in tensors.items() if k.startswith("disc.")}
        self._generator.load_state_dict(gen_state)
        self._discriminator.load_state_dict(disc_state)
        self._generator.to(device)
        self._discriminator.to(device)
        if "_train_cond_matrix" in tensors:
            self._train_cond_matrix = tensors["_train_cond_matrix"].cpu().numpy()
        self.fitted = True

    def unload(self) -> None:
        self._generator = None
        self._discriminator = None
        release_memory()
