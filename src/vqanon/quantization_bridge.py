"""Training-only continuous reconstruction and detached hard/soft agreement.

No inference path or model parameters are added. The continuous view uses the
same encoder and head; only the existing quantized view is exported.
"""
import torch.nn.functional as F
from .nsf_acoustics import nsf_acoustic_loss


def quantization_bridge_loss(hard_prediction, continuous_prediction, target, mean, std):
    if hard_prediction.shape != continuous_prediction.shape or target.shape != hard_prediction.shape:
        raise ValueError('Matching hard, continuous and target Mel shapes required')
    continuous_native, _ = nsf_acoustic_loss(continuous_prediction,target,mean,std)
    agreement = F.smooth_l1_loss(hard_prediction,continuous_prediction.detach(),beta=.5)
    return .5*continuous_native + .25*agreement, dict(continuous_native=continuous_native,agreement=agreement)
