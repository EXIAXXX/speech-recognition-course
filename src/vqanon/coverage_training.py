"""Context/mask-aware trainer with one atomic model/optimizer/coverage checkpoint."""
import copy
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from .audio import MelTransform
from .common import atomic_save_json,load_tensor_file,replace_with_retry
from .coverage_data import CoverageDataset,CoverageLedger,reconstruction_terms,discriminator_terms
from .full_pass import FullPassSchedule
from .losses import MultiResolutionSTFTLoss
from .model import Anonymizer,DiscriminatorBank
from .training import encoder_ramp_multiplier,stability_failure


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'].cpu())
    if s['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])


class CoverageTrainer:
    schema='context_frame_coverage_v1'

    def __init__(self,manifest,config,device,mode='reconstruction',center=128,context=32):
        self.config=copy.deepcopy(config);self.device=torch.device(device);self.mode=mode
        if config.get('coverage',{}).get('deterministic',False):
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        if mode not in ('reconstruction','gan'):raise ValueError('Unknown training mode')
        self.data=CoverageDataset(manifest,config,center,context)
        self.schedule=FullPassSchedule(self.data.lengths,self.data.digest,config['seed'],center)
        self.ledger=CoverageLedger();self.center=center;self.context=context
        self.settings=config['train'];self.micro=self.settings['batch_size']
        self.effective=self.micro*self.settings['grad_accumulation']
        self.model=Anonymizer(config).to(self.device).train()
        self.bank=DiscriminatorBank(config).to(self.device).train() if mode=='gan' else None
        self.optimizer=torch.optim.AdamW([
            dict(params=self.model.content.net.parameters(),lr_scale=self.settings.get('encoder_lr_scale',1.)),
            dict(params=self.model.content.quantizer.parameters(),lr_scale=self.settings.get('codebook_lr_scale',1.)),
            dict(params=self.model.prosody.parameters(),lr_scale=1.),
            dict(params=self.model.decoder.parameters(),lr_scale=1.)],
            lr=self.settings['learning_rate'],betas=self.settings['betas'])
        self.d_optimizer=torch.optim.AdamW(self.bank.parameters(),lr=self.settings['learning_rate'],betas=self.settings['betas']) if self.bank else None
        self.amp=bool(self.settings.get('amp',False) and self.device.type=='cuda')
        self.scaler=torch.amp.GradScaler('cuda',init_scale=1024,enabled=self.amp)
        self.d_scaler=torch.amp.GradScaler('cuda',init_scale=1024,enabled=self.amp)
        self.mel=MelTransform(config['audio']).to(self.device)
        self.stft=MultiResolutionSTFTLoss(self.settings['stft_resolutions']).to(self.device)
        self.step=0;self.parent_updates=0;self.low_streak=0;self.overflow_retries=0
        self.protocol=dict(schema=self.schema,config=self.config,mode=mode,center=center,context=context,
            schedule_fingerprint=self.schedule.fingerprint,manifest_sha256=self.data.digest,
            objective='valid central Mel + valid central MRSTFT + masked VQ; GAN/feature matching only in gan mode',
            padding='Mel ln1e-5, prosody0; invalid physical output zero before Mel; valid central waveform cropped per tile',
            partial_hop='raw trailing partial hop allowed only as Mel-analysis context; excluded from central waveform coverage')
        self.fingerprint=hashlib.sha256(json.dumps(self.protocol,sort_keys=True).encode()).hexdigest()

    def initialize(self,parent=None):
        if parent:
            state=load_tensor_file(parent)
            if state['config']['model']!=self.config['model'] or state['config']['audio']!=self.config['audio']:
                raise ValueError('Parent model/audio mismatch')
            self.model.load_state_dict(state['model'],strict=True);self.optimizer.load_state_dict(state['optimizer'])
            self.scaler.load_state_dict(state['scaler']);self.parent_updates=state['step']
            if self.bank and state.get('discriminator') is not None:
                self.bank.load_state_dict(state['discriminator']);self.d_optimizer.load_state_dict(state['d_optimizer'])
                self.d_scaler.load_state_dict(state['d_scaler'])
            restore_rng(dict(python=state['rng_python'],numpy=state['rng_numpy'],torch=state['rng_torch'],cuda=state['rng_cuda']))
        quantizer=self.model.content.quantizer
        if hasattr(quantizer,'initialized') and not bool(quantizer.initialized):
            with torch.no_grad():
                encoded=[self.model.content.encode(self.data.load(i)['mel'][:,:3000][None].to(self.device))
                         for i in range(min(self.settings.get('vq_init_items',32),len(self.data.rows)))]
                quantizer.initialize_from_data(torch.cat(encoded,dim=-1))

    def _learning_rate(self):
        base=self.settings['learning_rate']*self.settings.get('lr_decay',1.)**self.schedule.epoch
        for i,group in enumerate(self.optimizer.param_groups):
            group['lr']=base*group.get('lr_scale',1.)*(encoder_ramp_multiplier(self.settings,self.parent_updates+self.step) if i==0 else 1.)
        if self.d_optimizer:
            for group in self.d_optimizer.param_groups:group['lr']=base

    def update(self):
        started=time.perf_counter();q=self.model.content.quantizer
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        for retry in range(17):
            tiles=self.schedule.begin(self.effective);attempt_rng=rng_state();self._learning_rate()
            self.model.train();self.model.content.net.requires_grad_(self.parent_updates+self.step>=self.settings.get('encoder_warmup_steps',0))
            self.optimizer.zero_grad(set_to_none=True)
            if self.bank:self.bank.requires_grad_(True);self.d_optimizer.zero_grad(set_to_none=True)
            q.begin_update();totals={}
            try:
                for left in range(0,len(tiles),self.micro):
                    selected=tiles[left:left+self.micro];batch=self.data.batch(selected,self.device);factor=len(selected)/len(tiles)
                    with torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.amp):
                        full,vq,stats=self.model(batch['mel'],batch['prosody'],batch['speaker'],batch['code_weights'])
                        mel,spectral,fake=reconstruction_terms(full,batch,self.mel,self.stft,self.context,self.data.hop)
                        critic=adv=fm=full.new_zeros((),dtype=torch.float32)
                        if self.bank:
                            critic,_=discriminator_terms(self.bank,fake,batch,self.data.hop)
                            self.d_scaler.scale(critic*factor).backward()
                            self.bank.requires_grad_(False)
                            adv,fm=discriminator_terms(self.bank,fake,batch,self.data.hop,generator=True)
                        loss=self.settings['mel_weight']*mel+self.settings.get('stft_weight',0)*spectral+self.settings.get('vq_weight',1)*vq+adv+self.settings['feature_matching_weight']*fm
                    if not torch.isfinite(loss) or not torch.isfinite(critic) or not torch.isfinite(full).all():
                        raise RuntimeError('Nonfinite coverage training objective/output')
                    self.scaler.scale(loss*factor).backward()
                    if self.bank:self.bank.requires_grad_(True)
                    for k,v in dict(loss=loss,mel_l1=mel,stft=spectral,vq=vq,d=critic,adversarial=adv,feature_matching=fm,
                        perplexity=stats['perplexity'],active_codes=stats['active_codes'],encoder_rms=stats['encoder_rms']).items():
                        totals[k]=totals.get(k,0.)+float(v.detach())*factor
                failure=stability_failure(totals,self.settings)
                low=totals['active_codes']<self.settings.get('min_active_codes',0) or totals['perplexity']<self.settings.get('min_perplexity',0)
                next_low=self.low_streak+1 if low and self.parent_updates+self.step>=self.settings.get('encoder_warmup_steps',0) else 0
                if next_low>=self.settings.get('collapse_patience',20):failure=failure or 'Persistent low codebook diversity'
                if failure:raise RuntimeError(failure)
                self.scaler.unscale_(self.optimizer)
                # Frozen EMA groups have no gradients: PyTorch returns a CPU
                # zero for those groups even when the active network is CUDA.
                norms=[torch.nn.utils.clip_grad_norm_(g['params'],self.settings.get('max_grad_norm',10.)).to(self.device) for g in self.optimizer.param_groups]
                bad=any(not bool(torch.isfinite(n)) for n in norms);d_bad=False
                if self.bank:
                    self.d_scaler.unscale_(self.d_optimizer)
                    d_norm=torch.nn.utils.clip_grad_norm_(self.bank.parameters(),self.settings.get('max_grad_norm',10.))
                    d_bad=not bool(torch.isfinite(d_norm))
                if bad or d_bad:
                    if not self.amp:raise RuntimeError('Nonfinite full-precision gradients')
                    self.scaler.update(new_scale=self.scaler.get_scale()/2 if bad else self.scaler.get_scale())
                    if self.bank:self.d_scaler.update(new_scale=self.d_scaler.get_scale()/2 if d_bad else self.d_scaler.get_scale())
                    q.discard_update();self.schedule.rollback();restore_rng(attempt_rng);self.overflow_retries+=1
                    continue
                self.scaler.step(self.optimizer);self.scaler.update()
                if self.bank:self.d_scaler.step(self.d_optimizer);self.d_scaler.update()
                q.commit_update();self.schedule.commit();self.ledger.commit(tiles);self.step+=1;self.low_streak=next_low
                if self.device.type=='cuda':torch.cuda.synchronize(self.device)
                totals.update(step=self.step,model_updates=self.parent_updates+self.step,seconds=time.perf_counter()-started,
                    gradient_norm=float(torch.stack(norms).square().sum().sqrt()),tiles_this_update=len(tiles),
                    pass_index=self.schedule.epoch,pass_cursor=self.schedule.cursor,
                    supervised_frames=self.ledger.frames,unique_frames=self.ledger.unique_frames,
                    encoder_learning_rate=self.optimizer.param_groups[0]['lr'],overflow_retries=self.overflow_retries)
                return totals
            except Exception:
                q.discard_update();self.schedule.rollback()
                if self.bank:self.bank.requires_grad_(True)
                raise
        raise RuntimeError('Too many AMP retries; last committed checkpoint remains recoverable')

    def save(self,path):
        if self.model.content.quantizer._pending is not None:raise RuntimeError('Cannot save pending EMA transaction')
        state=dict(schema=self.schema,protocol=self.protocol,fingerprint=self.fingerprint,model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),scaler=self.scaler.state_dict(),
            discriminator=self.bank.state_dict() if self.bank else None,
            d_optimizer=self.d_optimizer.state_dict() if self.bank else None,d_scaler=self.d_scaler.state_dict() if self.bank else None,
            step=self.step,parent_updates=self.parent_updates,low_streak=self.low_streak,overflow_retries=self.overflow_retries,
            schedule=self.schedule.state_dict(),ledger=self.ledger.state_dict(),rng=rng_state())
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.pending.pt')
        torch.save(state,temporary);replace_with_retry(temporary,path)
        atomic_save_json(path.parent/'checkpoint_status.json',dict(step=self.step,saved=True,checkpoint=str(path),
            time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))

    def restore(self,path):
        s=load_tensor_file(path)
        if s['schema']!=self.schema or s['fingerprint']!=self.fingerprint:
            raise ValueError('Checkpoint data/config/context/mode protocol changed')
        self.model.load_state_dict(s['model'],strict=True);self.optimizer.load_state_dict(s['optimizer']);self.scaler.load_state_dict(s['scaler'])
        if self.bank:
            self.bank.load_state_dict(s['discriminator']);self.d_optimizer.load_state_dict(s['d_optimizer']);self.d_scaler.load_state_dict(s['d_scaler'])
        self.step=s['step'];self.parent_updates=s['parent_updates'];self.low_streak=s['low_streak'];self.overflow_retries=s['overflow_retries']
        self.schedule.load_state_dict(s['schedule']);self.ledger.load_state_dict(s['ledger'])
        expected=CoverageLedger();size=len(self.schedule.base)
        if self.schedule.epoch:
            expected.draws=self.schedule.epoch*size
            expected.frames=self.schedule.epoch*sum(v for _,_,v in self.schedule.base)
            expected.updates=self.schedule.epoch*((size+self.effective-1)//self.effective)
            expected.ranges={i:[(0,n)] for i,n in enumerate(self.data.lengths)}
        for left in range(0,self.schedule.cursor,self.effective):
            if left+self.effective>self.schedule.cursor and self.schedule.cursor!=size:
                raise ValueError('Saved cursor splits an effective update')
            expected.commit([self.schedule.base[i] for i in self.schedule.order[left:min(left+self.effective,self.schedule.cursor)]])
        if self.ledger.state_dict()!=expected.state_dict() or self.ledger.updates!=self.step:
            raise ValueError('Coverage ledger and optimizer update cursor disagree')
        restore_rng(s['rng'])
