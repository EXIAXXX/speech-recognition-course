"""Teacher-matched cycle and spectral-envelope objectives, never output filters."""
import librosa
import torch
import torch.nn.functional as F
from torch import nn


class TeacherCycleShapeLoss(nn.Module):
    """Match the whole32..320-sample ACF curve(50..500Hz) to a teacher.

    A low error requires the teacher's period and sub-period structure. This
    does not maximize periodicity, choose a lag, or force unvoiced sound tonal.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer('window',torch.hann_window(2048))

    def forward(self,predicted,target):
        if predicted.ndim!=2 or predicted.shape!=target.shape or predicted.size(-1)<2048:
            raise ValueError('Matching batch waveforms >=2048 samples required')
        def curve(wave):
            frames=wave.float().unfold(-1,2048,160)
            centered=(frames-frames.mean(-1,keepdim=True))*self.window
            spectrum=torch.fft.rfft(centered,n=4096)
            acf=torch.fft.irfft(spectrum.abs().square(),n=4096)[...,:321]
            # Overlap-aware normalization; all requested lags are well below N.
            energy=torch.cat((centered.new_zeros(*centered.shape[:-1],1),centered.square().cumsum(-1)),dim=-1)
            lags=torch.arange(32,321,device=wave.device)
            norm=((energy[...,-1:]-energy[...,lags])*energy[...,2048-lags]).clamp_min(1e-12).sqrt()
            return acf[...,32:321]/norm,frames.square().mean(-1)
        estimate,_=curve(predicted);reference,power=curve(target.detach())
        active=power>torch.maximum(power.amax(-1,keepdim=True)*10**(-35/10),power.new_tensor(1e-8))
        error=F.smooth_l1_loss(estimate,reference,reduction='none',beta=.1).mean(-1)
        return (error*active).sum()/active.sum().clamp_min(1)


class TeacherMelEnvelopeLoss(nn.Module):
    """Compare actual wave-output formants and high-band spectral slopes.

    The same mild frequency averaging applies to both loss inputs only. Raw
    inference output is untouched; fricatives and real resonances are labels.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer('window',torch.hann_window(1024))
        self.register_buffer('basis',torch.from_numpy(librosa.filters.mel(sr=16000,n_fft=1024,n_mels=80,fmin=40,fmax=8000)))

    def forward(self,predicted,target):
        if predicted.ndim!=2 or predicted.shape!=target.shape or predicted.size(-1)<1024:
            raise ValueError('Matching batch waveforms >=1024 samples required')
        def mel(wave):
            magnitude=torch.stft(wave.float(),1024,hop_length=160,window=self.window,
                center=True,pad_mode='constant',return_complex=True).abs()
            return (self.basis@magnitude).clamp_min(1e-5).log(),magnitude.square().mean(1)
        estimate,_=mel(predicted);reference,power=mel(target.detach())
        active=power>torch.maximum(power.amax(-1,keepdim=True)*10**(-35/10),power.new_tensor(1e-8))
        def smooth(value):
            # Preserve time resolution; compare broad formant envelopes rather
            # than penalizing every natural harmonic peak.
            return F.avg_pool2d(F.pad(value[:,None],(0,0,2,2),mode='replicate'),(5,1),stride=1)[:,0]
        a,b=smooth(estimate),smooth(reference)
        values=[]
        for left,right in [(0,40),(40,80)]:
            error=(a[:,left:right]-b[:,left:right]).abs().mean(1)
            values.append((error*active).sum()/active.sum().clamp_min(1))
        slope=(a[:,40:].diff(dim=1)-b[:,40:].diff(dim=1)).abs().mean(1)
        return torch.stack(values).mean()+.5*(slope*active).sum()/active.sum().clamp_min(1)
