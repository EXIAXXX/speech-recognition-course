"""Explicit optional reference-cycle supervision for the main waveform model.

No inference change. The existing trainer's cropped valid waveform pairs are
used, so silence/padding cannot become extra supervision. Core trainer remains
unchanged; the added coefficient is recorded in its configuration/fingerprint.
"""
import torch
from torch import nn
from .losses import MultiResolutionSTFTLoss
from .low_band_supervision import LowBandCycleLoss


def deterministic_prefix_sum(value):
    """Inclusive pairwise scan; fixed addition order on CPU and CUDA."""
    result=value
    stride=1
    while stride<value.size(-1):
        result=torch.cat((result[...,:stride],result[...,stride:]+result[...,:-stride]),dim=-1)
        stride*=2
    return result


class DeterministicCycleLoss(LowBandCycleLoss):
    def curves(self,wave):
        if wave.ndim!=2 or wave.size(-1)<self.size:
            raise ValueError('Batch16k float audio >= analysis window required')
        frames=wave.float().unfold(-1,self.size,self.hop)
        centered=(frames-frames.mean(-1,keepdim=True))*self.window
        low=torch.fft.irfft(torch.fft.rfft(centered)*self.taper,n=self.size)
        spectrum=torch.fft.rfft(low,n=self.size*2)
        acf=torch.fft.irfft(spectrum.abs().square(),n=self.size*2)[...,:321]
        power=torch.cat((low.new_zeros(*low.shape[:-1],1),deterministic_prefix_sum(low.square())),dim=-1)
        norm=((power[...,-1:]-power[...,self.lags])*power[...,self.size-self.lags]).clamp_min(1e-12).sqrt()
        return acf[...,self.lags]/norm,frames.square().mean(-1),low.square().mean(-1)


class CycleSTFTLoss(nn.Module):
    def __init__(self, resolutions, coefficient, window=2048, hop=320):
        super().__init__()
        if not 0 <= coefficient <= 20:
            raise ValueError('Cycle coefficient must be finite within [0,20]')
        self.coefficient = float(coefficient)
        self.spectral = MultiResolutionSTFTLoss(resolutions)
        self.cycle = DeterministicCycleLoss(window=window, hop=hop)

    def forward(self, predicted, target):
        loss, stats = self.spectral(predicted, target)
        if not self.coefficient:
            return loss, stats
        if predicted.size(-1) < self.cycle.size:
            # Short real tails: use their actual duration, never pad it into a
            # fake cycle window. Other waveform/Mel objectives still apply.
            return loss, {**stats, 'cycle': loss.detach()*0}
        with torch.autocast(device_type=predicted.device.type, enabled=False):
            cycle = self.cycle(predicted.float(), target.detach().float())
        return loss+self.coefficient*cycle, {**stats, 'cycle': cycle.detach()}


def continue_with_cycle_recipe(trainer, state, coefficient):
    """Declared objective change; retain optimizer/RNG/schedule/coverage/EMA.

    This is deliberately distinct from restore(), which rejects changed
    fingerprints. A new recipe is checkpointed under the new fingerprint.
    """
    from .coverage_training import restore_rng
    old = state['protocol']; new = trainer.protocol
    if state['schema'] != trainer.schema or old['mode'] != new['mode'] or new['mode'] != 'reconstruction':
        raise ValueError('Requires matching main reconstruction trainer')
    if any(old[k] != new[k] for k in ('manifest_sha256', 'center', 'context', 'schedule_fingerprint')):
        raise ValueError('Changed dataset/context/schedule is not an objective-only transition')
    config = dict(trainer.config); recipe = config.pop('waveform_cycle_diagnostic', None)
    if config != old['config'] or recipe is None or recipe['coefficient'] != coefficient:
        raise ValueError('Only the declared cycle objective may change')
    if trainer.step or trainer.ledger.updates:
        raise ValueError('Objective transition requires a fresh trainer')
    trainer.model.load_state_dict(state['model'],strict=True)
    trainer.optimizer.load_state_dict(state['optimizer']); trainer.scaler.load_state_dict(state['scaler'])
    trainer.step=state['step'];trainer.parent_updates=state['parent_updates']
    trainer.low_streak=state['low_streak'];trainer.overflow_retries=state['overflow_retries']
    trainer.schedule.load_state_dict(state['schedule']);trainer.ledger.load_state_dict(state['ledger'])
    trainer.stft=CycleSTFTLoss(trainer.settings['stft_resolutions'],coefficient).to(trainer.device)
    restore_rng(state['rng'])

