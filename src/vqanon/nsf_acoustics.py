"""Auxiliary VQ/prosody→NSF Mel head; separate from paper waveform decoder."""
import math
import torch
from torch import nn
from .content_probe import NativeMelProbe


class NsfAcousticHead(NativeMelProbe):
    def __init__(self, content_dim=256, speaker_dim=192, width=256):
        super().__init__(content_dim, speaker_dim, width)
        self.output = nn.Conv1d(width, 128, 1)
        self.register_buffer('pitch_centers', torch.linspace(math.log(50),math.log(600),64).view(1,64,1))
        self.register_buffer('absolute_energy_mean', torch.zeros(()))
        self.register_buffer('absolute_energy_std', torch.ones(()))
        # NSF receives explicit F0. No old80-bin harmonic grid is reused here.
        self.condition = nn.Sequential(nn.Conv1d(68,width,1),nn.SiLU(),nn.Conv1d(width,width,1),nn.SiLU())
        self.injections = nn.ModuleList([nn.Conv1d(width,width,1) for _ in range(4)])
        self.condition_output = nn.Conv1d(width,128,1)
        nn.init.normal_(self.output.weight,std=.001)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.condition_output.weight)
        nn.init.zeros_(self.condition_output.bias)

    def initialize_shared(self, parent):
        self.input.load_state_dict({k.removeprefix('input.'):v for k,v in parent.items() if k.startswith('input.')})
        self.blocks.load_state_dict({k.removeprefix('blocks.'):v for k,v in parent.items() if k.startswith('blocks.')})
        self.injections.load_state_dict({k.removeprefix('injections.'):v for k,v in parent.items() if k.startswith('injections.')})
        with torch.no_grad():
            self.condition[0].weight.copy_(torch.cat((parent['condition.0.weight'][:,:64],parent['condition.0.weight'][:,144:148]),dim=1))
            self.condition[0].bias.copy_(parent['condition.0.bias'])
            self.condition[2].weight.copy_(parent['condition.2.weight'])
            self.condition[2].bias.copy_(parent['condition.2.bias'])

    def forward(self, content, prosody, speaker):
        uv = prosody[:,3:4]
        log_pitch = prosody[:,:1]*6
        radial = torch.exp(-.5*((log_pitch-self.pitch_centers)/.055).square())*uv
        absolute = (prosody[:,2:3]-self.absolute_energy_mean)/self.absolute_energy_std.clamp_min(.1)
        condition = self.condition(torch.cat((radial,uv,(log_pitch-math.log(150))*uv,absolute,prosody[:,1:2]),dim=1))
        value = self.input(torch.cat((content,prosody[:,:2],speaker[:,:,None].expand(-1,-1,content.size(-1))),dim=1))
        value = value+self.injections[0](condition)
        for block, injection in zip(self.blocks,self.injections[1:]):
            value = value+block(value)+injection(condition)
        return self.output(value)+self.condition_output(condition)


class HarmonicNsfAcousticHead(NsfAcousticHead):
    """Native128-bin F0 detail with bounded learned gains below2kHz.

    Starts as exactly the parent. The template supplies narrow harmonic detail,
    not source spectra or a fixed amount of periodicity. Target supervision may
    learn either sign, and bins above2kHz receive exactly zero from this branch.
    """
    def __init__(self,content_dim=256,speaker_dim=192,width=256):
        super().__init__(content_dim,speaker_dim,width)
        import librosa
        basis=librosa.filters.mel(sr=44100,n_fft=2048,n_mels=128,fmin=40,fmax=16000)
        centers=librosa.mel_frequencies(n_mels=130,fmin=40,fmax=16000)[1:-1]
        self.register_buffer('nsf_harmonic_basis',torch.from_numpy(basis))
        self.register_buffer('nsf_harmonic_taper',torch.from_numpy(((2000-centers)/800).clip(0,1)).float().view(1,128,1))
        self.register_buffer('nsf_target_scale',torch.ones(1,128,1))
        self.nsf_harmonic_gain=nn.Parameter(torch.zeros(1,128,1))

    def initialize_parent(self,parent,target_std):
        missing,unexpected=self.load_state_dict(parent,strict=False)
        assert not unexpected and set(missing)=={'nsf_harmonic_basis','nsf_harmonic_taper','nsf_target_scale','nsf_harmonic_gain'}
        self.nsf_target_scale.copy_(target_std)

    @torch.no_grad()
    def harmonic_detail(self,prosody):
        pitch=(prosody[:,0]*6).exp().clamp(50,600)
        voiced=prosody[:,3:4]
        frequencies=torch.arange(1025,device=prosody.device).float()*(44100/2048)
        harmonic=(frequencies[None,None]/pitch[:,:,None]).round().clamp_min(1)
        distance=frequencies[None,None]-harmonic*pitch[:,:,None]
        spectrum=torch.exp(-.5*(distance/16.).square())/harmonic.pow(1.2)+1e-5
        mel=(spectrum@self.nsf_harmonic_basis.T).clamp_min(1e-5).log().transpose(1,2)
        flat=mel.transpose(1,2).reshape(-1,1,128)
        smooth=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(flat,(3,3),mode='replicate'),7,stride=1)
        smooth=smooth.view(mel.size(0),mel.size(2),128).transpose(1,2)
        return (mel-smooth).clamp(-3,3)*voiced*self.nsf_harmonic_taper

    def forward(self,content,prosody,speaker):
        base=super().forward(content,prosody,speaker)
        return base+self.harmonic_detail(prosody)/self.nsf_target_scale*(.5*self.nsf_harmonic_gain.tanh())


def nsf_acoustic_loss(predicted, target, mean, std):
    import torch.nn.functional as F
    normalized = (target-mean)/std
    mel = F.l1_loss(predicted,normalized)
    delta = F.l1_loss(predicted.diff(dim=-1),normalized.diff(dim=-1))
    actual = predicted*std+mean
    energy = F.l1_loss(torch.logsumexp(actual,dim=1),torch.logsumexp(target,dim=1))
    # Same local spectral-detail rule on every training speaker/crop.
    def contrast(x):
        low = x[:,:56].transpose(1,2).reshape(-1,1,56)
        return low-F.avg_pool1d(F.pad(low,(2,2),mode='replicate'),5,stride=1)
    detail = F.l1_loss(contrast(actual),contrast(target))
    return 2*mel+.5*delta+.25*energy+.25*detail, {'mel':mel,'delta':delta,'energy':energy,'detail':detail}
