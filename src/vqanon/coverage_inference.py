"""Whole-utterance inference on the even content grid used by context training."""
import math
import torch
import torch.nn.functional as F


@torch.inference_mode()
def reconstruct_utterance(model,data,device,hop=160,context=32,return_stats=False):
    """Only Mel/prosody/speaker conditions enter the model; no waveform target.

    Pad both utterance edges as in training and add a final frame when needed.
    Upsampling therefore remains exactly2x on the50Hz content grid even for
    odd input lengths. A single full forward avoids waveform tile seams.
    Finite-context training versus full-sequence BiGRU is a disclosed mismatch.
    """
    mel,prosody,speaker=data['mel'],data['prosody'],data['speaker']
    frames=mel.size(-1)
    if mel.ndim!=2 or prosody.shape!=(2,frames) or frames<1 or context<0 or context%2:
        raise ValueError('Matching finite conditions and even nonnegative context required')
    if not all(torch.isfinite(x).all() for x in (mel,prosody,speaker)):
        raise ValueError('Nonfinite inference conditions')
    if model.training:raise ValueError('Reconstruction inference requires eval mode')
    right=context+frames%2
    mel=F.pad(mel,(context,right),value=math.log(1e-5))[None].to(device)
    prosody=F.pad(prosody,(context,right))[None].to(device)
    wave,_,stats=model(mel,prosody,speaker[None].to(device))
    if wave.shape!=(1,mel.size(-1)*hop) or not torch.isfinite(wave).all():
        raise RuntimeError('Unexpected generated waveform shape or nonfinite output')
    result=wave[0,context*hop:(context+frames)*hop].float().cpu()
    return (result,stats) if return_stats else result
