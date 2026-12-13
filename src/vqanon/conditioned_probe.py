"""Experimental explicit prosody conditioning; not the paper's waveform decoder."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch import nn

from .content_probe import HarmonicNativeMelProbe, sample_uniform, sample_prosody_masked


def explicit_prosody(data, frames, windowed=False):
    """Four native-grid channels; only scalar F0/energy, never target spectra.

    The first pair retains the parent's units, with voiced-aware interpolation.
    The third is *absolute* log STFT RMS, the fourth nearest-neighbour voicing.
    Calculate on complete utterances, then crop without renormalizing energy.
    """
    pro = sample_prosody_masked(data['prosody'], 160, frames)
    absolute = sample_uniform(data['energy'].unsqueeze(0), 160, frames)[0]
    uv = (pro[0] > 0).to(pro.dtype)
    if windowed:
        # The native Mel describes a 64ms Hann window, not a 10ms binary gate.
        # Integrate voiced support over that window on the source 10ms grid.
        # Do not average the actual voiced F0 contour; fill only boundary support.
        source = data['prosody'][:1]
        voiced = (source > 0).to(source.dtype)
        offsets = torch.arange(-3, 4, device=source.device, dtype=source.dtype) * .010
        kernel = (.5 + .5 * torch.cos(2 * math.pi * offsets / .064))
        kernel = (kernel / kernel.sum()).view(1, 1, -1)
        support = F.conv1d(F.pad(voiced.unsqueeze(0), (3, 3), mode='replicate'), kernel)[0]
        weighted = F.conv1d(F.pad((source * voiced).unsqueeze(0), (3, 3), mode='replicate'), kernel)[0]
        uv = sample_uniform(support, 160, frames)[0].clamp(0, 1)
        neighbours = sample_uniform(weighted, 160, frames)[0] / uv.clamp_min(1e-8)
        pro = pro.clone()
        pro[0] = torch.where(pro[0] > 0, pro[0], torch.where(uv > 1e-6, neighbours, 0.))
    return torch.stack((pro[0] / 6., torch.log1p(pro[1].clamp_min(0)),
        absolute.clamp_min(1e-6).log(), uv))


class ConditionedNativeMelProbe(HarmonicNativeMelProbe):
    """Inject pitch RBFs, harmonic detail, UV and absolute energy at each block.

    Zero-initialized injections allow exact parent initialization, conditional
    on identical first two input channels. All new temporal operations are
    pointwise, so the native-grid context radius remains six frames.
    """
    def __init__(self, content_dim=256, speaker_dim=192, width=256):
        super().__init__(content_dim, speaker_dim, width)
        self.register_buffer('pitch_centers', torch.linspace(math.log(50), math.log(600), 64).view(1, 64, 1))
        self.register_buffer('absolute_energy_mean', torch.zeros(()))
        self.register_buffer('absolute_energy_std', torch.ones(()))
        # 64 pitch RBFs + 80 harmonic bands + UV, log pitch, absolute/relative energy.
        self.condition = nn.Sequential(nn.Conv1d(148, width, 1), nn.SiLU(),
            nn.Conv1d(width, width, 1), nn.SiLU())
        self.injections = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(4)])
        self.condition_output = nn.Conv1d(width, 80, 1)
        for layer in [*self.injections, self.condition_output]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, content, prosody, speaker):
        if prosody.ndim != 3 or prosody.size(1) != 4:
            raise ValueError('Explicit conditioning requires four-channel prosody')
        base_pro = prosody[:, :2]
        uv = prosody[:, 3:4]
        log_pitch = base_pro[:, :1] * 6.
        radial = torch.exp(-.5 * ((log_pitch - self.pitch_centers) / .055).square()) * uv
        detail = self.harmonic_detail(base_pro) * uv
        absolute = (prosody[:, 2:3] - self.absolute_energy_mean) / self.absolute_energy_std.clamp_min(.1)
        features = torch.cat((radial, detail, uv, (log_pitch - math.log(150)) * uv,
            absolute, base_pro[:, 1:2]), dim=1)
        condition = self.condition(features)
        value = self.input(torch.cat((content, base_pro,
            speaker.unsqueeze(-1).expand(-1, -1, content.size(-1))), dim=1))
        value = value + self.injections[0](condition)
        for block, injection in zip(self.blocks, self.injections[1:]):
            value = value + block(value) + injection(condition)
        return (self.output(value) + self.condition_output(condition)
            + detail / self.target_scale * self.harmonic_gain.tanh())


def harmonic_contrast_loss(prediction, target, mean, std):
    """Supervise low-band frequency contrasts that scalar Mel L1 can average.

    Uses the true target only as a training label, with no inference bypass.
    The first 40 Mel bins resolve most low-frequency harmonic structure.
    """
    estimate = prediction * std + mean
    def detail(value):
        low = value[:, :40].transpose(1, 2).reshape(-1, 1, 40)
        return low - F.avg_pool1d(F.pad(low, (2, 2), mode='replicate'), 5, stride=1)
    return F.l1_loss(detail(estimate), detail(target))
