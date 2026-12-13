"""Matched residual readouts for locating information loss, not deployment."""
import math
import torch
from torch import nn


class RepresentationReadout(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.input = nn.Conv1d(128 + 256 + 4 + 192 + 64, width, 1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Conv1d(width, width, 3, padding=d, dilation=d),
                          nn.SiLU(), nn.Conv1d(width, width, 1)) for d in (1, 2, 4)
        ])
        self.output = nn.Conv1d(width, 128, 1)
        self.register_buffer('pitch_centers', torch.linspace(math.log(50), math.log(600), 64)[None, :, None])
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, base, features, prosody, speaker):
        radial = torch.exp(-.5 * ((prosody[:, :1] * 6 - self.pitch_centers) / .055).square()) * prosody[:, 3:4]
        value = self.input(torch.cat((base, features, prosody,
            speaker[:, :, None].expand(-1, -1, base.size(-1)), radial), dim=1))
        for block in self.blocks:
            value = (value + block(value)) / math.sqrt(2)
        return base + self.output(value)
