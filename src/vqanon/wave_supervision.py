"""Phase-independent supervision of harmonic structure and speech envelopes."""
import torch
import torch.nn.functional as F
from torch import nn


class HarmonicShapeLoss(nn.Module):
    """Match reference low-frequency spectral detail; never maximize a fixed lag."""
    def __init__(self):
        super().__init__()
        for size in [2048,4096]:
            self.register_buffer(f'window_{size}',torch.hann_window(size))

    def forward(self,prediction,target):
        if prediction.ndim!=2 or prediction.shape!=target.shape or prediction.size(-1)<4096:
            raise ValueError('Aligned batch waveforms >=4096 samples required')
        losses=[]
        for size in [2048,4096]:
            def spectrum(wave):
                return torch.stft(wave.float(),size,hop_length=256,window=getattr(self,f'window_{size}'),
                    center=True,pad_mode='constant',return_complex=True).abs()
            ref=spectrum(target.detach());est=spectrum(prediction)
            left,right=round(50*size/16000),round(1500*size/16000)+1
            def detail(spec):
                low=spec[:,left:right].clamp_min(1e-5).log().transpose(1,2)
                flat=low.reshape(-1,1,low.size(-1))
                smooth=F.avg_pool1d(F.pad(flat,(4,4),mode='replicate'),9,stride=1)
                return (flat-smooth).view_as(low)
            energy=ref.square().mean(1)
            mask=energy>torch.maximum(energy.amax(-1,keepdim=True)*10**(-35/10),energy.new_tensor(1e-8))
            error=(detail(est)-detail(ref)).abs().mean(-1)
            losses.append((error*mask).sum()/mask.sum().clamp_min(1))
        return torch.stack(losses).mean()


def envelope_loss(prediction,target):
    """Match log-RMS trajectories, including legitimate reference consonants."""
    if prediction.ndim!=2 or prediction.shape!=target.shape:
        raise ValueError('Aligned batch waveforms required')
    result=[]
    for size in [160,320,640]:
        def energy(wave):
            return wave.unfold(-1,size,80).square().mean(-1).clamp_min(1e-8).log()*.5
        result.append(F.l1_loss(energy(prediction),energy(target.detach())))
    return torch.stack(result).mean()


def acoustic_crop(row,start,frames=48,context=32):
    """Crop full-utterance frozen codes; leave native-grid context intact."""
    if start<context or start+frames+context>row['target'].size(-1):
        raise ValueError('Both acoustic/vocoder context margins must be present')
    selection=slice(start-context,start+frames+context)
    return row['codes'][:,selection],row['pro'][:,selection],row['speaker'],row['target'][:,selection]
