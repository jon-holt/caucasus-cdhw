"""Global reproducibility controls."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed every RNG we touch so results are bit-reproducible where possible.

    Seeds Python ``random``, NumPy, the ``PYTHONHASHSEED`` env var, and — if
    available — PyTorch (CPU and MPS/CUDA).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():  # pragma: no cover
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch not installed
        pass
