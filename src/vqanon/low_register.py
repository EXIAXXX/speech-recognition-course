"""Bounded low-register acoustic residual, with the existing decoder frozen."""
import math
import torch
from torch import nn


def low_register_gate(prosody):
    """Full below80Hz, cosine transition80..100Hz, zero above100Hz or UV."""
    f0 = (prosody[:, :1] * 6).exp()
    position = ((f0 - 80.) / 20.).clamp(0, 1)
    return .5 * (1 + torch.cos(math.pi * position)) * prosody[:, 3:4].clamp(0, 1)


class LowRegisterResidual(nn.Module):
    """Read predicted Mel + scalar prosody only; target audio is never input.

    Zero output starts as exact12. Six native frames of temporal context.
    Above100Hz and above Mel bin40 the output is identically unchanged.
    The gate is signal-based and identical for every utterance and speaker.
    """
    def __init__(self, mean, std, width=128):
        super().__init__()
        self.register_buffer('mean', mean.detach().clone())
        self.register_buffer('std', std.detach().clone())
        mask = torch.ones(80)
        mask[32:40] = .5 * (1 + torch.cos(torch.linspace(0, math.pi, 8)))
        mask[40:] = 0
        self.register_buffer('frequency_mask', mask.view(1, 80, 1))
        self.input = nn.Conv1d(84, width, 3, padding=1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.SiLU(), nn.Conv1d(width, width, 5, padding=2),
            nn.SiLU(), nn.Conv1d(width, width, 1)) for _ in range(2)])
        self.output = nn.Conv1d(width, 80, 3, padding=1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    def forward(self, base, prosody):
        if base.ndim != 3 or base.size(1) != 80 or prosody.shape != (base.size(0), 4, base.size(-1)):
            raise ValueError('Use aligned native [batch,80,time] Mel and four-channel prosody')
        value = self.input(torch.cat(((base - self.mean) / self.std.clamp_min(.1), prosody), 1))
        for block in self.blocks:
            value = value + block(value)
        delta = 1.25 * self.output(value).tanh() * self.frequency_mask * low_register_gate(prosody)
        return base + delta


class PitchAwareLowRegisterResidual(LowRegisterResidual):
    """Frozen13 + zero-initialized pitch/harmonic-aware low-register adapter.

    A 48ms neighbourhood authorizes a learned correction across brief pitch
    dropouts. It does not label the gap voiced or fill an F0 input value.
    The learned predictor sees original UV and Mel, and may output no change.
    Long silence and sustained high-register regions remain exactly unchanged.
    """
    def __init__(self, mean, std, width=128):
        super().__init__(mean,std,width)
        import librosa
        self.register_buffer('harmonic_mel_basis',torch.from_numpy(librosa.filters.mel(sr=16000,n_fft=1024,n_mels=80,fmin=0,fmax=8000)))
        self.register_buffer('pitch_centers',torch.linspace(math.log(50),math.log(110),64).view(1,64,1))
        self.pitch_input=nn.Conv1d(228,width,3,padding=1)
        self.pitch_blocks=nn.ModuleList([nn.Sequential(nn.SiLU(),nn.Conv1d(width,width,5,padding=2),
            nn.SiLU(),nn.Conv1d(width,width,1)) for _ in range(2)])
        self.pitch_output=nn.Conv1d(width,80,3,padding=1)
        nn.init.zeros_(self.pitch_output.weight);nn.init.zeros_(self.pitch_output.bias)

    def freeze_parent(self):
        for layer in [self.input,self.blocks,self.output]:layer.requires_grad_(False)

    @staticmethod
    def correction_gate(prosody):
        import torch.nn.functional as F
        return F.max_pool1d(low_register_gate(prosody),7,stride=1,padding=3)

    def forward(self,base,prosody):
        from .content_probe import HarmonicNativeMelProbe
        inherited=super().forward(base,prosody)
        uv=prosody[:,3:4]
        radial=torch.exp(-.5*((prosody[:,:1]*6-self.pitch_centers)/.018).square())*uv
        detail=HarmonicNativeMelProbe.harmonic_detail(self,prosody[:,:2])*uv
        # Read the common base, so old and new six-frame paths are parallel;
        # feeding inherited13 here would compose them into a twelve-frame path.
        value=self.pitch_input(torch.cat(((base-self.mean)/self.std.clamp_min(.1),prosody,radial,detail),1))
        for block in self.pitch_blocks:value=value+block(value)
        delta=.75*self.pitch_output(value).tanh()*self.frequency_mask*self.correction_gate(prosody)
        return inherited+delta
