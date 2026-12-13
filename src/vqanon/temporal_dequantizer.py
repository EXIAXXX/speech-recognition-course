"""Auxiliary deterministic decoder of original VQ codes; no extra side channel."""
import torch
from torch import nn
import torch.nn.functional as F


class TemporalDequantizer(nn.Module):
    def __init__(self, channels=256, width=256, radius=3, use_context=True):
        super().__init__()
        self.radius = radius
        self.use_context = use_context
        self.input = nn.Conv1d(channels, width, 2*radius+1)
        self.hidden = nn.Sequential(nn.SiLU(), nn.Conv1d(width,width,1), nn.SiLU(), nn.Conv1d(width,width,1), nn.SiLU())
        self.output = nn.Conv1d(width,channels,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, codes):
        if self.use_context:
            value = self.input(F.pad(codes,(self.radius,self.radius),mode='replicate'))
        else:
            # Same parameter tensors, but each temporal tap reads the center.
            # Equal nominal parameters do not imply equal effective capacity.
            value = F.conv1d(codes,self.input.weight.sum(dim=-1,keepdim=True),self.input.bias)
        return codes + self.output(self.hidden(value))


def latent_recovery_loss(prediction, target):
    return F.mse_loss(prediction,target) + .25*F.mse_loss(prediction.diff(dim=-1),target.diff(dim=-1))
