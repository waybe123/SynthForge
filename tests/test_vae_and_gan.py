"""Tests for VAE and GAN neural tabular generators (CPU and CUDA)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from synthforge import GANGenerator, VAEGenerator


def _make_mixed_df(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    seg = rng.choice(["alpha", "beta", "gamma"], size=n, p=[0.5, 0.3, 0.2])
    x1 = rng.normal(0.0, 1.0, size=n) + np.where(seg == "alpha", 2.0, 0.0)
    x2 = 0.6 * x1 + rng.normal(0.0, 0.5, size=n)
    k = rng.integers(0, 10, size=n)
    return pd.DataFrame({"seg": seg, "x1": x1, "x2": x2, "k": k})


def test_vae_reparameterize_and_training_cpu(tmp_path) -> None:
    df = _make_mixed_df()
    vae = VAEGenerator(
        latent_dim=8,
        hidden_dims=(32, 16),
        epochs=15,
        beta=0.3,
        device="cpu",
        seed=42,
    )
    vae.fit(df.iloc[:180], val_data=df.iloc[180:], checkpoint_dir=tmp_path / "ckpt")

    # Verify reparameterization produces stochastic samples in train/sample mode and deterministic output under fixed torch seed
    mu = torch.zeros(4, 8)
    logvar = torch.zeros(4, 8)
    torch.manual_seed(0)
    z1 = vae._model.reparameterize(mu, logvar)
    torch.manual_seed(0)
    z2 = vae._model.reparameterize(mu, logvar)
    assert torch.allclose(z1, z2)
    assert not torch.allclose(z1, torch.zeros_like(z1))

    # Real training reduces loss over epochs
    assert vae.training_history[-1]["loss"] < vae.training_history[0]["loss"]
    assert "val_loss" in vae.training_history[-1]
    assert (tmp_path / "ckpt" / "vae_epoch_15.pt").exists()

    # Resume checkpoint
    vae_resumed = VAEGenerator(
        latent_dim=8, hidden_dims=(32, 16), epochs=17, beta=0.3, device="cpu", seed=42
    )
    vae_resumed.fit(df.iloc[:180], resume_from_checkpoint=tmp_path / "ckpt" / "vae_epoch_15.pt")
    assert len(vae_resumed.training_history) == 2

    syn = vae.generate(150, batch_size=50, seed=9)
    assert len(syn) == 150
    assert list(syn.columns) == list(df.columns)


@pytest.mark.parametrize("loss_type", ["wgan_gp", "bce"])
def test_gan_training_and_mode_collapse_diagnostics(loss_type: str) -> None:
    df = _make_mixed_df()
    gan = GANGenerator(
        latent_dim=16,
        generator_dims=(32, 32),
        discriminator_dims=(32, 32),
        loss_type=loss_type,
        critic_steps=2,
        epochs=10,
        device="cpu",
        seed=42,
    )
    gan.fit(df)
    assert len(gan.training_history) == 10
    last = gan.training_history[-1]
    assert "g_loss" in last and "d_loss" in last and "sample_diversity" in last

    syn = gan.generate(200, seed=42)
    assert len(syn) == 200
    diag = gan.diagnose_mode_collapse(syn, df)
    assert "numeric_std_ratios" in diag
    assert "categorical_coverage" in diag


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_vae_and_gan_execution() -> None:
    df = _make_mixed_df(200)
    vae = VAEGenerator(latent_dim=8, hidden_dims=(32, 16), epochs=5, device="cuda", seed=42)
    vae.fit(df)
    assert vae.training_metadata["device"].startswith("cuda")
    syn_v = vae.generate(100, seed=42)
    assert len(syn_v) == 100

    gan = GANGenerator(
        latent_dim=16, generator_dims=(32, 32), discriminator_dims=(32, 32), epochs=5, device="cuda", seed=42
    )
    gan.fit(df)
    assert gan.training_metadata["device"].startswith("cuda")
    syn_g = gan.generate(100, seed=42)
    assert len(syn_g) == 100
