from __future__ import annotations

import platform
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .common import ROOT, save_json
from .model import Anonymizer, DiscriminatorBank


def grid_tone_statistics(wave: np.ndarray, sample_rate: int, hop: int) -> dict:
    """Detect frame-grid locking relative to a reference, not speech quality."""
    from scipy.signal import welch
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1 or len(wave) < 2 * hop or not np.isfinite(wave).all():
        raise ValueError("Grid diagnostic requires a finite 1-D waveform >= two hops")
    wave = wave[:len(wave) // hop * hop]
    frequency, power = welch(wave, sample_rate, nperseg=min(8192, len(wave)))
    grid_hz = sample_rate / hop
    comb = (np.abs(frequency - np.round(frequency / grid_hz) * grid_hz) <= 2.5) & (frequency >= 80)
    comb_fraction = float(power[comb].sum() / max(power[frequency >= 80].sum(), 1e-12))
    centered = wave - wave.mean()
    locked = centered.reshape(-1, hop).mean(0)
    phase_fraction = float(np.sqrt(np.mean(locked ** 2)) / max(np.sqrt(np.mean(centered ** 2)), 1e-12))
    return {"grid_comb_power_fraction": comb_fraction,
            "phase_locked_grid_rms_fraction_dc_removed": phase_fraction}


def doctor(output: str) -> dict:
    result = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
              "cuda_available": torch.cuda.is_available(),
              "hub_endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
              "free_disk_GiB": shutil.disk_usage(ROOT).free / 2 ** 30,
              "training_performed": False}
    try:
        status = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                                 "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        result["nvidia_smi"] = status.stdout.strip() or status.stderr.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        result["nvidia_smi"] = str(error)
    if torch.cuda.is_available():
        value = torch.arange(16, device="cuda", dtype=torch.float32)
        result["cuda_tensor_sum"] = float(value.sum())
        result["gpu"] = torch.cuda.get_device_name(0)
        result["vram_GiB"] = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    save_json(output, result)
    return result


def synthetic_audio(output: str, seconds: float, seed: int) -> dict:
    if seconds < 0.5 or seconds > 30:
        raise ValueError("Diagnostic tone duration must be between 0.5 and 30 seconds")
    sample_rate = 16000
    time_axis = np.arange(round(seconds * sample_rate)) / sample_rate
    frequency = 145 + 22 * np.sin(2 * np.pi * 1.3 * time_axis)
    phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
    voiced = ((time_axis % 0.8) < 0.6).astype(float)
    envelope = np.minimum(1, time_axis * 20) * np.minimum(1, (seconds - time_axis) * 20)
    wave = 0.17 * (np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase))
    wave = wave * voiced * envelope + np.random.default_rng(seed).normal(0, 0.0005, len(time_axis))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave, sample_rate, subtype="PCM_16")
    result = {"path": str(path.resolve()), "synthetic": True, "speech": False,
              "purpose": "engineering diagnostic only; not a privacy/ASR/emotion evaluation", "seed": seed}
    save_json(path.with_suffix(".json"), result)
    return result


def forward_check(config: dict, device: torch.device, output: str, features=None, discriminators=False) -> dict:
    from .common import load_tensor_file
    model = Anonymizer(config).to(device)
    model.eval()
    hop = config["audio"]["hop_length"]
    frames = config["train"]["segment_samples"] // hop
    if features:
        data = load_tensor_file(features)
        frames = min(frames, data["mel"].size(-1))
        frames -= frames % 2
        mel = data["mel"][:, :frames].unsqueeze(0).to(device)
        prosody = data["prosody"][:, :frames].unsqueeze(0).to(device)
        speaker = data["speaker"].unsqueeze(0).to(device)
    else:
        mel = torch.randn(1, config["audio"]["n_mels"], frames, device=device)
        prosody = torch.randn(1, 2, frames, device=device)
        speaker = torch.randn(1, config["model"]["speaker_dim"], device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        if hasattr(model.content.quantizer, "initialized"):
            model.content.quantizer.initialize_from_data(model.content.encode(mel))
        wave, vq_loss, stats = model(mel, prosody, speaker)
        branches = None
        if discriminators:
            bank = DiscriminatorBank(config).to(device).eval()
            branches = len(bank(wave))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    assert wave.shape == (1, frames * hop), (wave.shape, frames * hop)
    if not torch.isfinite(wave).all() or not torch.isfinite(vq_loss):
        raise RuntimeError("Non-finite model output")
    result = {"config": config["name"], "device": str(device), "input_mel_shape": list(mel.shape),
              "wave_shape": list(wave.shape), "parameters": sum(p.numel() for p in model.parameters()),
              "seconds": time.perf_counter() - started, "vq_loss": float(vq_loss),
              "active_codes": int(stats["active_codes"]), "discriminator_branches": branches,
              "peak_allocated_MiB": torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None,
              "training_performed": False, "weights": "random initialization",
              "vq_initialized_from_diagnostic_input": hasattr(model.content.quantizer, "initialized"),
              "synthetic_input": features is None, "config_snapshot": config}
    save_json(output, result)
    return result
