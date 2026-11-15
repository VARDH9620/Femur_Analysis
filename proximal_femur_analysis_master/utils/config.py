"""Shared configuration helpers and project bootstrap."""
from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

try:
    import torch
except ImportError:  # torch is optional for the classical path; lazily required
    torch = None     # by seed_everything() / get_device() only.

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"PyYAML is required: {exc}")


def project_root() -> Path:
    """Return the directory containing train.py / configs/."""
    # configs is a sibling of the scripts.
    here = Path(__file__).resolve().parent
    return here.parent


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Load the YAML config from *path* (defaults to configs/config.yaml)."""
    if path is None:
        path = project_root() / "configs" / "config.yaml"
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    # Normalise: ensure output_dir/checkpoint_dir exist on demand (callers do).
    return cfg


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    """Persist a config dict to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a simple stderr handler."""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=level, format=fmt,
                        datefmt="%Y-%m-%d %H:%M:%S",
                        force=True)


def seed_everything(seed: int = 42) -> None:
    """Seed python, numpy and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass


def get_device(prefer_cuda: bool = True):
    """Pick CUDA if available & requested, else CPU.

    Requires ``torch``; raises a clear :class:`ImportError` if it is missing
    so callers that genuinely need a device fail loudly rather than at import.
    """
    if torch is None:
        raise ImportError("torch is required for get_device(); install it "
                          "with the CPU/CUDA command from requirements.txt")
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_output_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Create and return the output directory paths."""
    out = Path(cfg["paths"]["output_dir"])
    ckpt = Path(cfg["paths"]["checkpoint_dir"])
    for d in (out, ckpt):
        d.mkdir(parents=True, exist_ok=True)
    return {
        "output_dir": out,
        "checkpoint_dir": ckpt,
    }


# When scripts are run directly, add the project root to sys.path so that
# `data`, `models`, `analysis`, `utils` import as top-level packages.
_root = project_root()
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
