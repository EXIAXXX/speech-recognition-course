"""Waveform spectral objectives, separate from the cached 25 ms log-Mel input."""
from __future__ import annotations

import torch
from torch import nn


class GridExcessLoss(nn.Module):
    """Penalize excess frame-grid harmonics, NOT all low-pitch harmonics.

    The 40-hop window gives exact frame-grid bins. Reference amplitudes form
    the per-window allowance, so genuine reference harmonics are not forced
    to zero. This is a diagnostic training choice, not a privacy metric.
    """
    def __init__(self, hop_length: int, periods: int = 40):
        super().__init__()
        if hop_length < 2 or periods < 2:
            raise ValueError('Grid hop/periods must be >=2')
        self.hop_length = hop_length
        self.periods = periods
        self.size = hop_length * periods
        self.register_buffer('window', torch.hann_window(self.size))

    def forward(self, predicted, target):
        if predicted.ndim != 2 or predicted.shape != target.shape:
            raise ValueError('Grid loss expects matching [batch, samples]')
        if predicted.size(-1) < self.size:
            raise ValueError('Grid loss input shorter than its analysis window')
        with torch.autocast(device_type=predicted.device.type, enabled=False):
            def spectrum(wave):
                frames = wave.float().unfold(-1, self.size, self.size // 4)
                return torch.fft.rfft(frames * self.window.float(), dim=-1).abs()
            estimate = spectrum(predicted)
            reference = spectrum(target.detach())
            # Include the Hann main lobe (bin +/-1), skip DC and Nyquist.
            centers = torch.arange(self.periods, self.size // 2, self.periods, device=predicted.device)
            bins = (centers[:, None] + torch.arange(-1, 2, device=predicted.device)).flatten()
            excess = (estimate[..., bins] - reference[..., bins]).clamp_min(0)
            denominator = torch.linalg.vector_norm(reference, dim=-1).clamp_min(1.)
            return (torch.linalg.vector_norm(excess, dim=-1) / denominator).mean()


class ReferencePeriodicityLoss(nn.Module):
    """Match reference autocorrelation at its supplied F0; phase-independent."""
    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(1024))

    def forward(self, predicted, target, normalized_prosody):
        if predicted.ndim != 2 or predicted.shape != target.shape:
            raise ValueError('Use aligned [batch,samples] waveforms')
        def autocorrelation(wave):
            frames = wave.float().unfold(-1, 1024, 256)
            frames = (frames - frames.mean(-1, keepdim=True)) * self.window
            power = torch.fft.rfft(frames, n=2048).abs().square()
            acf = torch.fft.irfft(power, n=2048)[..., :1024]
            return acf / acf[..., :1].clamp_min(1e-6)
        estimate, reference = autocorrelation(predicted), autocorrelation(target.detach())
        log_f0 = normalized_prosody[:, 0, 2:2 + estimate.size(1)] * 6.
        if log_f0.size(-1) != estimate.size(1):
            raise ValueError('Prosody timestamps do not cover periodicity windows')
        voiced = (log_f0 >= 3.912023) & (log_f0 <= 6.39693)
        lag = (16000 / log_f0.exp().clamp(50, 600)).round().long().clamp(1, 1023)
        ref = reference.gather(-1, lag.unsqueeze(-1)).squeeze(-1)
        est = estimate.gather(-1, lag.unsqueeze(-1)).squeeze(-1)
        # Ignore near-silent reference windows; no incentive to synthesize buzz in silence.
        energy = target.detach().unfold(-1, 1024, 256).square().mean(-1)
        mask = voiced & (energy > 1e-6)
        return ((ref - est).abs() * mask).sum() / mask.sum().clamp_min(1)


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, resolutions):
        super().__init__()
        self.resolutions = [tuple(map(int, item)) for item in resolutions]
        if not self.resolutions:
            raise ValueError("At least one STFT resolution is required")
        for index, (n_fft, hop, window) in enumerate(self.resolutions):
            if not 0 < hop <= window <= n_fft:
                raise ValueError("STFT resolutions must satisfy 0 < hop <= window <= n_fft")
            self.register_buffer(f"window_{index}", torch.hann_window(window))

    def forward(self, predicted, target):
        if predicted.shape != target.shape or predicted.ndim != 2:
            raise ValueError("STFT loss expects matching [batch, samples] tensors")
        with torch.autocast(device_type=predicted.device.type, enabled=False):
            predicted = predicted.float()
            target = target.detach().float()
            convergence, magnitude = [], []
            for index, (n_fft, hop, window) in enumerate(self.resolutions):
                kwargs = dict(n_fft=n_fft, hop_length=hop, win_length=window,
                              window=getattr(self, f"window_{index}").float(),
                              center=True, pad_mode="constant", return_complex=True)
                estimate = torch.stft(predicted, **kwargs).abs().clamp_min(1e-5)
                reference = torch.stft(target, **kwargs).abs().clamp_min(1e-5)
                # Per-example norm; a 1.0 magnitude-norm floor prevents silence
                # from dividing by an almost-zero reference spectrum.
                error = torch.linalg.vector_norm((estimate - reference).flatten(1), dim=1)
                scale = torch.linalg.vector_norm(reference.flatten(1), dim=1).clamp_min(1.0)
                convergence.append((error / scale).mean())
                magnitude.append((estimate.log() - reference.log()).abs().mean())
            spectral_convergence = torch.stack(convergence).mean()
            log_magnitude = torch.stack(magnitude).mean()
        return spectral_convergence + log_magnitude, {
            "stft_sc": spectral_convergence.detach(), "stft_log": log_magnitude.detach(),
        }
