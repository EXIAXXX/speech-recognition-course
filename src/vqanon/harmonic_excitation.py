"""Optional learned F0 excitation for the full VQ/BiGRU/HiFiGAN model.

Explicit architectural extension, NOT the paper baseline. The signal uses
only the supplied logF0/energy, never original waveform/spectral harmonics.
"""
import math
import torch
import torch.nn.functional as F
from torch import nn
from .coverage_cycle import deterministic_prefix_sum


def harmonic_source(prosody,hop=160,sample_rate=16000,harmonics=8):
    if prosody.ndim!=3 or prosody.size(1)!=2 or not torch.isfinite(prosody).all():
        raise ValueError('Finite [batch,2,frames] logF0/energy required')
    if hop<1 or sample_rate<1 or harmonics<1:
        raise ValueError('Positive signal dimensions required')
    logf=prosody[:,0].float();uv=logf>0
    if ((logf[uv].exp()<40)|(logf[uv].exp()>700)).any():
        raise ValueError('Voiced F0 outside declared40..700Hz range')
    # Fixed-grid hold preserves known timestamps. Float64 accumulation limits
    # long-utterance phase error; no randomness and no waveform target.
    hz=torch.where(uv,logf.exp(),torch.zeros_like(logf)).repeat_interleave(hop,-1)
    phase=deterministic_prefix_sum(hz.double()/sample_rate)*(2*math.pi)
    indices=torch.arange(1,harmonics+1,device=prosody.device,dtype=torch.float64)[None,:,None]
    source=torch.sin(phase[:,None]*indices).float()
    # Continuous gate avoids hard voiced/unvoiced waveform jumps; it cannot
    # create a signal in a wholly unvoiced or silent utterance.
    energy=prosody[:,1].float().clamp_min(0)
    gate=uv.float()*(energy/(1+energy))
    gate=F.interpolate(gate[:,None],size=hz.size(-1),mode='linear',align_corners=False)
    return source*gate/indices.float().sqrt()


class PitchExcitedAnonymizer(nn.Module):
    def __init__(self,base,hop=160):
        super().__init__()
        self.content=base.content;self.prosody=base.prosody;self.decoder=base.decoder
        self.hop=hop
        channels=self.decoder.post.in_channels
        self.excitation_projection=nn.Conv1d(8,channels,1)
        nn.init.zeros_(self.excitation_projection.weight);nn.init.zeros_(self.excitation_projection.bias)

    def forward(self,mel,prosody,speaker,code_weights=None):
        content,vq,stats=self.content(mel,code_weights)
        content=F.interpolate(content,size=mel.size(-1),mode='nearest')
        rhythm,_=self.prosody(prosody.transpose(1,2))
        local=torch.cat((content,rhythm.transpose(1,2)),dim=1)
        decoder=self.decoder
        value=decoder.pre(local)+decoder.speaker(speaker.unsqueeze(-1))
        for upsample,blocks in zip(decoder.upsamples,decoder.blocks):
            value=upsample(F.leaky_relu(value,.1))
            value=sum(block(value) for block in blocks)/len(blocks)
        source=harmonic_source(prosody,hop=self.hop)
        value=value+self.excitation_projection(source)
        wave=torch.tanh(decoder.post(F.leaky_relu(value,.1))).squeeze(1)
        return wave,vq,stats


def attach_excitation(trainer,parent):
    """Declared extension with exact old weights/moments and zero new path."""
    from .coverage_training import restore_rng
    old=parent['protocol'];config=dict(trainer.config)
    recipe=config.pop('harmonic_excitation',None)
    if recipe!=dict(kind='learned_f0_harmonics_v1',harmonics=8,zero_initial_projection=True):
        raise ValueError('Explicit excitation recipe required')
    if old['config']!=config or old['mode']!=trainer.mode or trainer.mode!='reconstruction':
        raise ValueError('Baseline recipe must be unchanged apart from declared extension')
    if any(old[k]!=trainer.protocol[k] for k in ('manifest_sha256','center','context','schedule_fingerprint')):
        raise ValueError('Changed coverage protocol')
    trainer.model.load_state_dict(parent['model'],strict=True)
    trainer.optimizer.load_state_dict(parent['optimizer']);trainer.scaler.load_state_dict(parent['scaler'])
    trainer.model=PitchExcitedAnonymizer(trainer.model,trainer.data.hop).to(trainer.device)
    trainer.optimizer.add_param_group(dict(params=trainer.model.excitation_projection.parameters(),lr_scale=1.,lr=trainer.settings['learning_rate']))
    trainer.step=parent['step'];trainer.parent_updates=parent['parent_updates']
    trainer.low_streak=parent['low_streak'];trainer.overflow_retries=parent['overflow_retries']
    trainer.schedule.load_state_dict(parent['schedule']);trainer.ledger.load_state_dict(parent['ledger'])
    restore_rng(parent['rng'])
