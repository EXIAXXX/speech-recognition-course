"""Optional excitation-only F0 interpolation; not a pitch correction filter."""
import numpy as np
import torch


def continuous_excitation_f0(f0):
    if f0.ndim!=1 or not torch.isfinite(f0).all() or (f0<0).any():
        raise ValueError('Finite nonnegative Hz vector required')
    source=f0.detach().cpu().numpy();voiced=source>0
    if not voiced.any():return f0.clone()
    filled=np.exp(np.interp(np.arange(len(source)),np.flatnonzero(voiced),np.log(source[voiced])))
    result=torch.as_tensor(filled,device=f0.device,dtype=f0.dtype)
    # Avoid a log/exp roundoff change to any measured voiced F0 value.
    result[voiced]=f0[voiced]
    return result
