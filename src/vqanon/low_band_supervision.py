"""Band-limited cycle supervision on training signals, never output filtering.

The old full-band ACF can be dominated by stronger upper harmonics. This loss
matches the teacher's low-band autocorrelation curve rather than maximizing a
single period or forcing all input frames to be voiced. No F0 replacement.
"""
import torch
import torch.nn.functional as F
from torch import nn


class LowBandCycleLoss(nn.Module):
    def __init__(self,sample_rate=16000,window=4096,hop=160):
        super().__init__()
        self.size=window;self.hop=hop
        self.register_buffer('window',torch.hann_window(window))
        frequency=torch.fft.rfftfreq(window,1/sample_rate)
        # Smooth shoulders avoid a sharp cutoff; only loss inputs are filtered.
        taper=((frequency-30)/20).clamp(0,1)*((650-frequency)/150).clamp(0,1)
        self.register_buffer('taper',taper)
        self.register_buffer('lags',torch.arange(32,321))

    def curves(self,wave):
        if wave.ndim!=2 or wave.size(-1)<self.size:raise ValueError('Batch16k float audio >=4096 samples required')
        frames=wave.float().unfold(-1,self.size,self.hop)
        centered=(frames-frames.mean(-1,keepdim=True))*self.window
        low=torch.fft.irfft(torch.fft.rfft(centered)*self.taper,n=self.size)
        spectrum=torch.fft.rfft(low,n=self.size*2)
        acf=torch.fft.irfft(spectrum.abs().square(),n=self.size*2)[...,:321]
        power=torch.cat((low.new_zeros(*low.shape[:-1],1),low.square().cumsum(-1)),dim=-1)
        norm=((power[...,-1:]-power[...,self.lags])*power[...,self.size-self.lags]).clamp_min(1e-12).sqrt()
        return acf[...,self.lags]/norm,frames.square().mean(-1),low.square().mean(-1)

    def forward(self,predicted,target):
        if predicted.shape!=target.shape:raise ValueError('Teacher waveform must match prediction shape')
        estimate,_,_=self.curves(predicted)
        reference,power,lowpower=self.curves(target.detach())
        active=(power>torch.maximum(power.amax(-1,keepdim=True)*10**(-35/10),power.new_tensor(1e-8)))
        active=active & (lowpower>power*1e-4)
        error=F.smooth_l1_loss(estimate,reference,reduction='none',beta=.1).mean(-1)
        return (error*active).sum()/active.sum().clamp_min(1)
