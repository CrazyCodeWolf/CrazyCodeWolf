"""Seed helpers for reproducibility."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def set_all_seeds(seed: int) -> None:
    """Seed Python, NumPy, PyTorch, and environment RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id: Optional[int] = None, base_seed: int = 0) -> None:
    """Seed dataloader workers deterministically."""
    seed = base_seed + (worker_id or 0)
    random.seed(seed)
    np.random.seed(seed)
