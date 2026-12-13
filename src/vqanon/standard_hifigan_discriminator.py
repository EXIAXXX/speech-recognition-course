"""Standard HiFi-GAN MPD/MSD shapes, with transactional SN updates.

Architecture reference: jik876/hifi-gan, commit
4769534d45265d52a904b850da5a622601885777 (MIT; reference archived locally).
SN uses one power iteration per SUCCESSFUL optimizer update, not per forward.
This explicitly disclosed cadence keeps AMP retries from changing critic state.
"""
import time
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm


class TransactionalSpectralConv(nn.Conv1d):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        matrix=self.weight.detach().flatten(1)
        self.register_buffer('weight_u',F.normalize(torch.randn(matrix.size(0)),dim=0,eps=1e-12))
        self.register_buffer('weight_v',F.normalize(torch.randn(matrix.size(1)),dim=0,eps=1e-12))
        self.refine(20)

    @torch.no_grad()
    def refine(self,iterations=1):
        with torch.autocast(device_type=self.weight.device.type,enabled=False):
            matrix=self.weight.detach().float().flatten(1)
            for _ in range(iterations):
                self.weight_v.copy_(F.normalize(matrix.T@self.weight_u,dim=0,eps=1e-12))
                self.weight_u.copy_(F.normalize(matrix@self.weight_v,dim=0,eps=1e-12))

    def forward(self,value):
        with torch.autocast(device_type=self.weight.device.type,enabled=False):
            matrix=self.weight.float().flatten(1)
            sigma=torch.dot(self.weight_u,matrix@self.weight_v).clamp_min(1e-12)
            weight=self.weight/sigma
        return self._conv_forward(value,weight,self.bias)


class StandardPeriodDiscriminator(nn.Module):
    def __init__(self,period):
        super().__init__();self.period=period
        widths=(1,32,128,512,1024,1024)
        self.convs=nn.ModuleList([weight_norm(nn.Conv2d(widths[i],widths[i+1],(5,1),
            stride=(3 if i<4 else 1,1),padding=(2,0))) for i in range(5)])
        self.post=weight_norm(nn.Conv2d(1024,1,(3,1),padding=(1,0)))

    def forward(self,wave):
        value=wave[:,None];extra=(-value.size(-1))%self.period
        if extra:
            if extra>=value.size(-1):raise ValueError('Period padding exceeds real waveform')
            value=torch.cat((value,value[...,-extra-1:-1].flip(-1)),dim=-1)
        value=value.reshape(value.size(0),1,-1,self.period);features=[]
        for conv in self.convs:
            value=F.leaky_relu(conv(value),.1);features.append(value)
        value=self.post(value);features.append(value)
        return value.flatten(1),features


class StandardScaleDiscriminator(nn.Module):
    def __init__(self,spectral=False):
        super().__init__()
        spec=((1,128,15,1,1),(128,128,41,2,4),(128,256,41,2,16),
              (256,512,41,4,16),(512,1024,41,4,16),(1024,1024,41,1,16),(1024,1024,5,1,1))
        def conv(i,o,k,s,g):
            if spectral:return TransactionalSpectralConv(i,o,k,stride=s,padding=(k-1)//2,groups=g)
            return weight_norm(nn.Conv1d(i,o,k,stride=s,padding=(k-1)//2,groups=g))
        self.convs=nn.ModuleList([conv(*row) for row in spec]);self.post=conv(1024,1,3,1,1)

    def forward(self,wave):
        value=wave[:,None];features=[]
        for conv in self.convs:
            value=F.leaky_relu(conv(value),.1);features.append(value)
        value=self.post(value);features.append(value)
        return value.flatten(1),features


class StandardDiscriminatorBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.periods=nn.ModuleList([StandardPeriodDiscriminator(p) for p in (2,3,5,7,11)])
        self.scales=nn.ModuleList([StandardScaleDiscriminator(spectral=i==0) for i in range(3)])
        self.register_buffer('normalization_updates',torch.tensor(0,dtype=torch.long))

    def forward(self,wave):
        results=[module(wave) for module in self.periods]
        for i,module in enumerate(self.scales):
            if i:wave=F.avg_pool1d(wave[:,None],4,2,padding=2).squeeze(1)
            results.append(module(wave))
        return results

    @torch.no_grad()
    def commit_normalization(self):
        for module in self.scales[0].modules():
            if isinstance(module,TransactionalSpectralConv):module.refine()
        self.normalization_updates.add_(1)


def initialize_standard_gan(trainer,parent,gan):
    """Keep the phase-correct generator/history; initialize a fresh critic."""
    from .aligned_excitation import AlignedExcitedAnonymizer,AlignedCoverageDataset
    from .coverage_training import restore_rng
    config=dict(trainer.config);recipe=config.pop('standard_adversarial_diagnostic',None)
    if config!=parent['protocol']['config'] or recipe!={'gan':gan,'normalization':'once_per_successful_update'}:
        raise ValueError('Only declared adversarial objective/critic may change')
    if parent['protocol']['mode']!='reconstruction' or trainer.mode!=('gan' if gan else 'reconstruction'):
        raise ValueError('Expected reconstruction parent and declared target mode')
    if config.get('phase_alignment_diagnostic')!={'aligned':True}:raise ValueError('Requires corrected phase convention')
    if any(parent['protocol'][k]!=trainer.protocol[k] for k in ('manifest_sha256','center','context','schedule_fingerprint')):
        raise ValueError('Changed data/context/schedule')
    trainer.model=AlignedExcitedAnonymizer(trainer.model,trainer.data.hop).to(trainer.device)
    trainer.model.load_state_dict(parent['model'],strict=True)
    trainer.optimizer.add_param_group(dict(params=trainer.model.excitation_projection.parameters(),lr_scale=1.,lr=trainer.settings['learning_rate']))
    trainer.optimizer.load_state_dict(parent['optimizer']);trainer.scaler.load_state_dict(parent['scaler'])
    trainer.data=AlignedCoverageDataset(trainer.data.manifest_path,trainer.config,trainer.center,trainer.context)
    if gan:
        # Free the earlier lightweight critic before constructing the new one.
        trainer.bank=None;trainer.d_optimizer=None
        trainer.bank=StandardDiscriminatorBank().to(trainer.device).train()
        trainer.d_optimizer=torch.optim.AdamW(trainer.bank.parameters(),lr=trainer.settings['learning_rate'],betas=trainer.settings['betas'])
    trainer.step=parent['step'];trainer.parent_updates=parent['parent_updates']
    trainer.low_streak=parent['low_streak'];trainer.overflow_retries=parent['overflow_retries']
    trainer.schedule.load_state_dict(parent['schedule']);trainer.ledger.load_state_dict(parent['ledger'])
    restore_rng(parent['rng'])


from .coverage_training import CoverageTrainer


class StandardGanTrainer(CoverageTrainer):
    def update(self):
        started=time.perf_counter()
        metrics=super().update()
        if self.bank:self.bank.commit_normalization()
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        metrics['seconds']=time.perf_counter()-started
        return metrics
