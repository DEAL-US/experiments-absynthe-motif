from __future__ import annotations

import random
from pathlib import Path

import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def normalize_path(path_str: str) -> Path:
    """Convert a possibly Windows-style path string into a POSIX-style ``Path``."""
    return Path(path_str.replace("\\", "/"))
