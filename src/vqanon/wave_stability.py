"""Numerical training checks for floating-point, unencoded audio.

Bandlimited resampling can overshoot even a bounded source. Finite values
outside [-1,1] are valid training floats, not proof of numerical divergence.
PCM export/clipping quality checks are a separate concern and stay strict.
"""
import math
import torch


def training_stability_issues(loss, vq, encoder_rms, wave):
    issues=[]
    for name,value,limit in [('loss',loss,None),('vq',vq,10.),('encoder_rms',encoder_rms,2.)]:
        scalar=float(value.detach()) if torch.is_tensor(value) else float(value)
        if not math.isfinite(scalar):issues.append(name+' nonfinite')
        elif limit is not None and scalar>limit:issues.append(name+' exceeds limit')
    if not bool(torch.isfinite(wave.detach()).all()):issues.append('wave nonfinite')
    return issues
