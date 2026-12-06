"""Global seeding for reproducible experiments.

``seed_everything`` seeds Python, NumPy and (if installed) PyTorch/CUDA, and
optionally switches PyTorch to deterministic algorithms. It returns a dict
describing what was seeded so it can be logged alongside the run.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic: bool = True) -> dict[str, Any]:
    """Seed all known RNGs.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True and PyTorch is available, request deterministic
            cuDNN / algorithm behaviour (may slow training).

    Returns:
        A dict recording the seed and which backends were seeded.
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    info: dict[str, Any] = {"seed": seed, "python": True, "numpy": True, "torch": False}

    try:
        import torch
    except ImportError:
        return info

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    info["torch"] = True
    if deterministic:
        # Required by some CUDA ops when deterministic algorithms are enforced.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    info["deterministic"] = deterministic
    return info
