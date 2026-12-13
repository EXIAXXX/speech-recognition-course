"""Train/inference phase alignment using only preceding input logF0.

The third training-only channel is an utterance phase origin computed from
input conditions, never from target waveform phase. Inference still accepts
only the original two prosody channels and computes phase from utterance start.
"""
import math
import torch
import torch.nn.functional as F
from .coverage_cycle import deterministic_prefix_sum
from .coverage_data import CoverageDataset
from .harmonic_excitation import PitchExcitedAnonymizer


def aligned_source(prosody,phase_cycles=None,hop=160,sample_rate=16000):
    if prosody.ndim!=3 or prosody.size(1)!=2 or not torch.isfinite(prosody).all():
        raise ValueError('Finite logF0/energy required')
    logf=prosody[:,0].float();uv=logf>0
    if ((logf[uv].exp()<40)|(logf[uv].exp()>700)).any():raise ValueError('F0 outside40..700Hz')
    hz=torch.where(uv,logf.exp(),torch.zeros_like(logf)).repeat_interleave(hop,-1)
    phase=deterministic_prefix_sum(hz.double()/sample_rate)
    if phase_cycles is not None:
        if phase_cycles.shape!=(prosody.size(0),) or not torch.isfinite(phase_cycles).all():
            raise ValueError('Finite phase origin per example required')
        phase=phase+phase_cycles.double()[:,None]
    indices=torch.arange(1,9,device=prosody.device,dtype=torch.float64)[None,:,None]
    source=torch.sin(phase[:,None]*(2*math.pi)*indices).float()
    energy=prosody[:,1].float().clamp_min(0)
    gate=uv.float()*(energy/(1+energy))
    gate=F.interpolate(gate[:,None],size=hz.size(-1),mode='linear',align_corners=False)
    return source*gate/indices.float().sqrt()


class AlignedExcitedAnonymizer(PitchExcitedAnonymizer):
    def forward(self,mel,prosody,speaker,code_weights=None):
        if prosody.ndim!=3 or prosody.size(1) not in (2,3):raise ValueError('Expected2 conditions plus optional phase origin')
        origin=prosody[:,2,0] if prosody.size(1)==3 else None
        prosody=prosody[:,:2]
        content,vq,stats=self.content(mel,code_weights)
        content=F.interpolate(content,size=mel.size(-1),mode='nearest')
        rhythm,_=self.prosody(prosody.transpose(1,2))
        local=torch.cat((content,rhythm.transpose(1,2)),dim=1)
        d=self.decoder;value=d.pre(local)+d.speaker(speaker.unsqueeze(-1))
        for upsample,blocks in zip(d.upsamples,d.blocks):
            value=upsample(F.leaky_relu(value,.1))
            value=sum(block(value) for block in blocks)/len(blocks)
        source=aligned_source(prosody,origin,hop=self.hop)
        wave=torch.tanh(d.post(F.leaky_relu(value+self.excitation_projection(source),.1))).squeeze(1)
        return wave,vq,stats


class AlignedCoverageDataset(CoverageDataset):
    def batch(self,tiles,device):
        result=super().batch(tiles,device);origins=[]
        for index,start,_ in tiles:
            data=self.load(index);left=max(0,start-self.context)
            # Use float32 exp just like runtime source generation, then sum
            # in float64. The origin is modulo one cycle and safe in float32.
            pitch=data['prosody'][0].to(device)
            hz=torch.where(pitch>0,pitch.exp(),0.)
            cycles=float(hz[:left].double().sum())*self.hop/self.sr
            origins.append(cycles%1.)
        anchors=torch.tensor(origins,dtype=torch.float32,device=device)[:,None,None]
        result['prosody']=torch.cat((result['prosody'],anchors.expand(-1,1,result['prosody'].size(-1))),1)
        return result


def initialize_phase_transition(trainer,parent,aligned):
    """Phase convention only; no optimizer, weights or coverage reset."""
    from .coverage_training import restore_rng
    config=dict(trainer.config);recipe=config.pop('phase_alignment_diagnostic',None)
    if config!=parent['protocol']['config'] or recipe!={'aligned':aligned}:
        raise ValueError('Only the declared phase convention may change')
    if trainer.mode!='reconstruction' or parent['protocol']['mode']!='reconstruction':raise ValueError('Reconstruction only')
    if any(trainer.protocol[k]!=parent['protocol'][k] for k in ('manifest_sha256','center','context','schedule_fingerprint')):
        raise ValueError('Changed context/data/schedule')
    cls=AlignedExcitedAnonymizer if aligned else PitchExcitedAnonymizer
    trainer.model=cls(trainer.model,trainer.data.hop).to(trainer.device)
    trainer.model.load_state_dict(parent['model'],strict=True)
    trainer.optimizer.add_param_group(dict(params=trainer.model.excitation_projection.parameters(),lr_scale=1.,lr=trainer.settings['learning_rate']))
    trainer.optimizer.load_state_dict(parent['optimizer']);trainer.scaler.load_state_dict(parent['scaler'])
    if aligned:trainer.data=AlignedCoverageDataset(trainer.data.manifest_path,trainer.config,trainer.center,trainer.context)
    trainer.step=parent['step'];trainer.parent_updates=parent['parent_updates']
    trainer.low_streak=parent['low_streak'];trainer.overflow_retries=parent['overflow_retries']
    trainer.schedule.load_state_dict(parent['schedule']);trainer.ledger.load_state_dict(parent['ledger'])
    restore_rng(parent['rng'])
