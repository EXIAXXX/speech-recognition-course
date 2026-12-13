"""Explicit objective-only transition retaining the trained standard critic."""
from .aligned_excitation import AlignedExcitedAnonymizer,AlignedCoverageDataset
from .standard_hifigan_discriminator import StandardDiscriminatorBank
from .coverage_cycle import CycleSTFTLoss
from .coverage_training import restore_rng


def initialize_gan_cycle(trainer,parent,coefficient):
    old=parent['protocol'];config=dict(trainer.config)
    recipe=config.pop('gan_cycle_diagnostic',None)
    if recipe!={'coefficient':coefficient} or config!=old['config']:
        raise ValueError('Only declared cycle objective may change')
    if trainer.mode!='gan' or old['mode']!='gan':raise ValueError('Existing GAN checkpoint required')
    if any(old[k]!=trainer.protocol[k] for k in ('manifest_sha256','center','context','schedule_fingerprint')):
        raise ValueError('Dataset/context/schedule changed')
    if trainer.step or trainer.ledger.updates:raise ValueError('Fresh trainer required')
    if config.get('standard_adversarial_diagnostic',{}).get('gan') is not True:
        raise ValueError('Standard trained critic required')
    trainer.model=AlignedExcitedAnonymizer(trainer.model,trainer.data.hop).to(trainer.device)
    trainer.model.load_state_dict(parent['model'],strict=True)
    trainer.optimizer.add_param_group(dict(params=trainer.model.excitation_projection.parameters(),lr_scale=1.,lr=trainer.settings['learning_rate']))
    trainer.optimizer.load_state_dict(parent['optimizer']);trainer.scaler.load_state_dict(parent['scaler'])
    trainer.bank=None;trainer.d_optimizer=None
    trainer.bank=StandardDiscriminatorBank().to(trainer.device)
    trainer.bank.load_state_dict(parent['discriminator'],strict=True)
    import torch
    trainer.d_optimizer=torch.optim.AdamW(trainer.bank.parameters(),lr=trainer.settings['learning_rate'],betas=trainer.settings['betas'])
    trainer.d_optimizer.load_state_dict(parent['d_optimizer']);trainer.d_scaler.load_state_dict(parent['d_scaler'])
    trainer.stft=CycleSTFTLoss(trainer.settings['stft_resolutions'],coefficient).to(trainer.device)
    trainer.data=AlignedCoverageDataset(trainer.data.manifest_path,trainer.config,trainer.center,trainer.context)
    trainer.step=parent['step'];trainer.parent_updates=parent['parent_updates']
    trainer.low_streak=parent['low_streak'];trainer.overflow_retries=parent['overflow_retries']
    trainer.schedule.load_state_dict(parent['schedule']);trainer.ledger.load_state_dict(parent['ledger'])
    restore_rng(parent['rng'])
