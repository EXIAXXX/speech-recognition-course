from __future__ import annotations

import json
import os
import random
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def configure_runtime() -> None:
    # Keep downloaded models on E:, without changing global environment variables.
    os.environ.setdefault("HF_HOME", str(ROOT / "data/models/huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    network_file = ROOT / "configs/runtime.yaml"
    if network_file.exists():
        network = yaml.safe_load(network_file.read_text(encoding="utf-8"))
        os.environ.setdefault("HF_ENDPOINT", network["hub_endpoint"])
    os.environ.setdefault("MPLBACKEND", "Agg")
    torch.set_num_threads(min(8, os.cpu_count() or 1))


def read_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    audio, model, train = (config[key] for key in ("audio", "model", "train"))
    if np.prod(model["upsample_rates"]) != audio["hop_length"]:
        raise ValueError("Decoder upsampling product must equal hop_length")
    if train["segment_samples"] % (2 * audio["hop_length"]):
        raise ValueError("segment_samples must be a multiple of 2 * hop_length")
    if train["grad_accumulation"] < 1:
        raise ValueError("grad_accumulation must be positive")
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run scripts/setup.ps1, then use .venv/Scripts/python.exe")
    return torch.device(value)


def save_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def replace_with_retry(source: str | Path, target: str | Path, attempts=8) -> None:
    """Windows readers/scanners can briefly deny replacement of an open file."""
    for attempt in range(attempts):
        try:
            Path(source).replace(target)
            return
        except OSError as error:
            transient = isinstance(error, PermissionError) or getattr(error, "winerror", None) in (5, 32, 33)
            if not transient or attempt + 1 == attempts:
                raise
            time.sleep(min(.01 * 2 ** attempt, .16))


def atomic_save_json(path: str | Path, data: dict, *, critical=True) -> bool:
    """Preserve the last complete JSON. Optional telemetry cannot abort training.

    Data/serialization errors always propagate. Only filesystem errors in an
    explicitly noncritical progress update may be skipped, with a warning.
    """
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    path = Path(path)
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        replace_with_retry(temporary, path)
        return True
    except OSError as error:
        if critical:
            raise
        warnings.warn(f"Noncritical progress update skipped; training continues: {path}: {error}", RuntimeWarning)
        return False
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass  # Do not let cleanup of our own temp file mask the result.


def load_tensor_file(path: str | Path, device="cpu"):
    # All feature/checkpoint files must originate from this project or a trusted source.
    return torch.load(path, map_location=device, weights_only=False)
