"""Seeding, device and precision selection."""

from __future__ import annotations

import random
import warnings

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and every GPU) in one call."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def epoch_seed(seed: int, epoch: int) -> int:
    """A distinct, reproducible seed for each (run seed, epoch) pair.

    Reseeding at the start of every epoch means epoch k always sees the same
    shuffle and augmentations, whatever happened before it. Phase 7 relies on
    this to make a resumed run identical to an uninterrupted one.
    """
    return (seed * 1_000_003 + epoch * 7_919) % 2**31


def resolve_device(name: str = "auto") -> torch.device:
    """Turn "auto" into the best available device; pass anything else through."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def resolve_precision(precision: str, device: torch.device) -> str:
    """Pick fp32, bf16 or fp16 for this device.

    bf16 keeps fp32's range of exponents with fewer digits of precision, so it needs no
    loss scaling. fp16 has a much smaller range: small gradients underflow to zero unless
    the loss is scaled up first (GradScaler). GPUs without fast bf16, such as the T4,
    get fp16. "auto" picks bf16 where possible, fp16 on other GPUs, and fp32 on CPU.
    """
    if precision not in ("auto", "fp32", "bf16", "fp16"):
        raise ValueError(f"precision must be auto, fp32, bf16 or fp16, got {precision!r}")
    if device.type != "cuda":
        if precision == "auto":
            return "fp32"
        if precision == "fp16":
            warnings.warn("fp16 needs a CUDA GPU; using bf16 instead", stacklevel=2)
            return "bf16"
        return precision
    bf16_ok = torch.cuda.is_bf16_supported()
    if precision == "auto":
        return "bf16" if bf16_ok else "fp16"
    if precision == "bf16" and not bf16_ok:
        warnings.warn("this GPU has no bf16 support; using fp16 with loss scaling", stacklevel=2)
        return "fp16"
    return precision


def autocast_dtype(precision: str) -> torch.dtype | None:
    """The dtype for torch.autocast, or None for full fp32."""
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
