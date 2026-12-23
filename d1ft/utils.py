from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write(path, writer: Callable) -> None:
    """Write to <path>.tmp, fsync, then rename: a crash never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_pt(obj, path) -> None:
    atomic_write(path, lambda f: torch.save(obj, f))


def load_pt(path):
    # Only for our own tensor/primitive-only files, not arbitrary third-party files.
    return torch.load(path, map_location="cpu", weights_only=True)


def save_json(obj, path) -> None:
    atomic_write(path, lambda f: f.write(
        json.dumps(obj, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False).encode("utf-8")))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()