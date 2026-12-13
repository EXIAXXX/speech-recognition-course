"""Aligned source-feature crops for joint VQ to NSF-Mel training."""
import math
import torch
import torch.nn.functional as F
from .nsf_control import HOP, SR


def encoder_crop(mel, start, frames, context=8, source_context=32):
    """Preserve the encoder's even-stride origin and physical timestamps."""
    if mel.ndim != 2 or start < context or frames < 1:
        raise ValueError('Use source [80,time], a positive center and head context')
    if mel.size(-1) % 2:
        mel = F.pad(mel, (0,1), mode='replicate')
    ratio = HOP / SR * 100
    left = max(0, 2*math.floor(((start-context)*ratio-source_context)/2))
    right = min(mel.size(-1), 2*math.ceil(((start+frames+context)*ratio+source_context)/2))
    if right <= left:
        raise ValueError('Source crop outside recording')
    return mel[:,left:right], left


def align_codes(codes, source_left, total_frames, start, frames, context=8):
    # Form interpolation fractions in the full-utterance coordinate system.
    # Subtract only integer code indices, avoiding crop-dependent roundoff.
    j=torch.arange(start-context,start+frames+context,device=codes.device)
    position=(j*(HOP*16000/SR)-(80.-HOP*16000/SR/2))/320
    position=position.clamp_min(0)
    global_left=position.long()
    fraction=position-global_left
    left=(global_left-source_left//2).clamp(0,codes.size(-1)-1)
    right=(global_left+1-source_left//2).clamp(0,codes.size(-1)-1)
    value=codes[:,left]*(1-fraction)+codes[:,right]*fraction
    return value.half().float()
