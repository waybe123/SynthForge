"""Tests for safe model serialization, SHA-256 verification, and hardware detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthforge import SyntheticDataGenerator, detect_hardware, load_model
from synthforge.exceptions import SerializationSecurityError


def test_hardware_detection() -> None:
    hw = detect_hardware()
    assert hw.cpu_count_logical >= 1
    assert hw.ram_total_mb > 0.0
    assert hw.recommended_device in {"cpu", "cuda"}


@pytest.mark.parametrize("method", ["independent", "copula", "vae", "gan"])
def test_save_load_consistency_and_checksum_verification(tmp_path, method: str) -> None:
    rng = np.random.default_rng(10)
    df = pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, size=120),
            "x2": rng.normal(5.0, 2.0, size=120),
            "cat": rng.choice(["p", "q"], size=120),
        }
    )
    kw = {"epochs": 4, "device": "cpu"} if method in {"vae", "gan"} else {}
    gen = SyntheticDataGenerator(method=method, seed=77, **kw)
    gen.fit(df)
    out1 = gen.generate(40, seed=99)

    model_dir = tmp_path / f"model_{method}"
    gen.save(model_dir)
    assert (model_dir / "config.json").exists()
    assert (model_dir / "checksums.sha256").exists()
    if method in {"vae", "gan"}:
        assert (model_dir / "weights.safetensors").exists()

    loaded = SyntheticDataGenerator.load(model_dir)
    out2 = loaded.generate(40, seed=99)
    assert out1.equals(out2)

    # Tampering config.json must trigger SerializationSecurityError
    cfg_path = model_dir / "config.json"
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SerializationSecurityError):
        SyntheticDataGenerator.load(model_dir, verify_checksums=True)


def test_reject_pickle_artifacts(tmp_path) -> None:
    bad_pkl = tmp_path / "evil.pkl"
    bad_pkl.write_bytes(b"not-a-safe-model")
    with pytest.raises(SerializationSecurityError):
        load_model(bad_pkl)

    bad_dir = tmp_path / "dir_with_pkl"
    bad_dir.mkdir()
    (bad_dir / "legacy.pickle").write_bytes(b"123")
    with pytest.raises(SerializationSecurityError):
        load_model(bad_dir)
