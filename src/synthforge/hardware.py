"""Hardware-aware execution utilities for CPU and CUDA devices."""

from __future__ import annotations

import gc
import os
from dataclasses import asdict, dataclass
from typing import Any

import psutil


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of detected compute resources."""

    cpu_count_logical: int
    cpu_count_physical: int
    ram_total_mb: float
    ram_available_mb: float
    cuda_available: bool
    gpu_name: str | None
    vram_total_mb: float
    vram_free_mb: float
    recommended_device: str
    mixed_precision_supported: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_torch_available() -> bool:
    """Check whether PyTorch is importable without forcing heavy imports elsewhere."""
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def detect_hardware() -> HardwareProfile:
    """Detect CPU, RAM, CUDA, and VRAM availability."""
    vm = psutil.virtual_memory()
    cpu_logical = os.cpu_count() or 1
    cpu_physical = psutil.cpu_count(logical=False) or cpu_logical

    cuda_available = False
    gpu_name: str | None = None
    vram_total_mb = 0.0
    vram_free_mb = 0.0
    mixed_precision_supported = False

    if is_torch_available():
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            try:
                gpu_name = torch.cuda.get_device_name(0)
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_free_mb = round(free_b / (1024 * 1024), 2)
                vram_total_mb = round(total_b / (1024 * 1024), 2)
                major, _ = torch.cuda.get_device_capability(0)
                mixed_precision_supported = major >= 7
            except RuntimeError:
                cuda_available = False

    recommended_device = "cuda" if cuda_available and vram_free_mb >= 512.0 else "cpu"
    return HardwareProfile(
        cpu_count_logical=cpu_logical,
        cpu_count_physical=cpu_physical,
        ram_total_mb=round(vm.total / (1024 * 1024), 2),
        ram_available_mb=round(vm.available / (1024 * 1024), 2),
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        recommended_device=recommended_device,
        mixed_precision_supported=mixed_precision_supported,
    )


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto', 'cpu', or 'cuda' safely."""
    normalized = device.lower().strip()
    if normalized == "cpu":
        return "cpu"
    profile = detect_hardware()
    if normalized == "auto":
        return profile.recommended_device
    if normalized.startswith("cuda"):
        if profile.cuda_available:
            return normalized
        return "cpu"
    raise ValueError(f"Unsupported device specification: {device!r}")


def get_process_memory_mb() -> float:
    """Return current process RSS memory in MB."""
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024 * 1024), 2)


def get_cuda_peak_memory_mb() -> float:
    """Return PyTorch CUDA peak allocated memory in MB, or 0.0 if unavailable."""
    if not is_torch_available():
        return 0.0
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)


def reset_cuda_peak_memory() -> None:
    """Reset PyTorch CUDA peak memory statistics if CUDA is available."""
    if not is_torch_available():
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def release_memory() -> None:
    """Release Python and CUDA cached memory cleanly."""
    gc.collect()
    if is_torch_available():
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def recommend_batch_size(
    num_rows: int,
    feature_dim: int,
    device: str = "cpu",
    requested_batch_size: int | None = None,
) -> int:
    """Choose a bounded batch size respecting 6 GB VRAM and system RAM constraints."""
    if requested_batch_size is not None and requested_batch_size > 0:
        return min(requested_batch_size, max(16, num_rows))
    if num_rows <= 256:
        return max(16, num_rows)
    if device.startswith("cuda"):
        profile = detect_hardware()
        if profile.vram_total_mb <= 6500:
            base = 256 if feature_dim <= 128 else 128
        else:
            base = 512 if feature_dim <= 256 else 256
    else:
        base = 256 if feature_dim <= 128 else 128
    return min(base, num_rows)
