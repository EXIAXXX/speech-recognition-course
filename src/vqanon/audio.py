from __future__ import annotations

import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch import nn


def remove_dc_offset(wave: np.ndarray) -> np.ndarray:
    """Remove only the utterance's constant offset, with no gain or filtering."""
    wave = np.asarray(wave)
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        raise ValueError('DC removal requires finite nonempty mono audio')
    return np.ascontiguousarray(wave.astype(np.float64) - wave.mean(dtype=np.float64), dtype=np.float32)


def read_audio(path: str | Path, sample_rate: int, remove_dc: bool = False) -> np.ndarray:
    wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if not np.isfinite(wave).all() or not len(wave):
        raise ValueError(f"Empty or non-finite audio: {path}")
    if rate != sample_rate:
        divisor = math.gcd(rate, sample_rate)
        wave = resample_poly(wave, sample_rate // divisor, rate // divisor).astype(np.float32)
    if np.max(np.abs(wave)) > 1.001:
        raise ValueError("Audio exceeds [-1,1]; convert the source to valid PCM first")
    if len(wave) < sample_rate // 4:
        raise ValueError("Use an audio clip of at least 0.25 seconds")
    if remove_dc:
        wave = remove_dc_offset(wave)
        # Centered float features may slightly exceed PCM range even when the
        # source is valid. Preserve them; clipping here would damage the input.
    return np.ascontiguousarray(wave)


class MelTransform(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.register_buffer("window", torch.hann_window(config["win_length"]))
        matrix = librosa.filters.mel(
            sr=config["sample_rate"], n_fft=config["n_fft"], n_mels=config["n_mels"],
            fmin=config["fmin"], fmax=config["fmax"],
        )
        self.register_buffer("mel_basis", torch.from_numpy(matrix))

    def forward(self, wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # float32 STFT is needed for numerical stability under mixed precision.
        with torch.autocast(device_type=wave.device.type, enabled=False):
            spectrum = torch.stft(
                wave.float(), n_fft=self.config["n_fft"],
                hop_length=self.config["hop_length"], win_length=self.config["win_length"],
                window=self.window.float(), center=True, pad_mode="constant", return_complex=True,
            ).abs()
            frames = wave.shape[-1] // self.config["hop_length"]
            spectrum = spectrum[..., :frames]
            mel = torch.log(torch.matmul(self.mel_basis.float(), spectrum).clamp_min(1e-5))
            energy = torch.sqrt(spectrum.square().mean(dim=-2).clamp_min(1e-12))
            return mel, energy


def extract_pitch(wave: np.ndarray, config: dict, frames: int) -> np.ndarray:
    if np.max(np.abs(wave)) < 1e-6:
        return np.zeros(frames, dtype=np.float32)
    method = config["pitch_method"]
    if method == "yaapt":
        from amfm_decompy import basic_tools, pYAAPT
        signal = basic_tools.SignalObj(wave.astype(np.float64), config["sample_rate"])
        recipe = config.get('yaapt_recipe', 'legacy_25ms_v1')
        if recipe == 'low_f0_40ms_v1':
            track = pYAAPT.yaapt(signal, frame_length=40., tda_frame_length=40.,
                                frame_space=10., f0_min=50., f0_max=500.)
            center = .020
        elif recipe == 'legacy_25ms_v1':
            track = pYAAPT.yaapt(signal, frame_length=25.0, frame_space=10.0)
            center = .0125
        else:
            raise ValueError(f'Unknown YAAPT recipe: {recipe}')
        values = np.asarray(track.samp_values, dtype=np.float32)
        # YAAPT frames are centred half a 25 ms window from the beginning.
        indices = np.rint((np.arange(frames) * 0.01 - center) / 0.01).astype(int)
        values = values[np.clip(indices, 0, len(values) - 1)]
    elif method == "pyin":
        # Explicit development alternative; never silently substitute for YAAPT.
        values, voiced, _ = librosa.pyin(
            wave, sr=config["sample_rate"], fmin=50, fmax=600,
            frame_length=config["n_fft"], hop_length=config["hop_length"],
            fill_na=0.0,
        )
        values = np.where(voiced, values, 0.0)[:frames]
        values = np.pad(values, (0, max(0, frames - len(values))))
    else:
        raise ValueError(f"Unsupported pitch_method: {method}")
    if len(values) != frames or not np.isfinite(values).all():
        raise ValueError("Invalid pitch track")
    return values.astype(np.float32)


def make_prosody(f0: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
    # f0 and energy: [..., T]. UV frames retain exactly zero pitch.
    log_f0 = torch.where(f0 > 0, torch.log(f0.clamp_min(1.0)), torch.zeros_like(f0))
    norm_energy = energy / energy.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.stack((log_f0, norm_energy), dim=-2)


def transform_f0(f0: torch.Tensor, strategy: str, factor: float = 1.0,
                 target_mean: float | None = None) -> torch.Tensor:
    if strategy == "original":
        return f0.clone()
    if strategy == "random":
        if factor <= 0:
            raise ValueError("F0 factor must be positive")
        return f0 * factor
    if strategy == "target_mean":
        voiced = f0 > 0
        if not voiced.any():
            return f0.clone()
        if target_mean is None or target_mean <= 0:
            raise ValueError("target_mean requires a positive target F0")
        return f0 * (target_mean / f0[voiced].mean())
    raise ValueError(f"Unknown F0 strategy: {strategy}")

def bound_excitation_pitch(f0: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Keep unvoiced frames at zero and log/exp round trips inside the decoder limits."""
    outside = (f0 > 0) & ((f0 < 40.001) | (f0 > 699.999))
    return torch.where(outside, f0.clamp(40.001, 699.999), f0), int(outside.sum())
