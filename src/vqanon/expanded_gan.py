"""Declared subset-to-full-train transfer; preserve learned GAN/Adam/EMA state."""
import copy
import torch
from .aligned_excitation import AlignedExcitedAnonymizer, AlignedCoverageDataset
from .standard_hifigan_discriminator import StandardDiscriminatorBank
from .coverage_cycle import CycleSTFTLoss
from .coverage_training import restore_rng


def expansion_config(parent):
    config = copy.deepcopy(parent['protocol']['config'])
    if config.get('gan_cycle_diagnostic') != {'coefficient': 0.}:
        raise ValueError('This stage continues the no-cycle control, not the failed cycle recipe')
    # Do not restart at the original, higher learning rate after epoch resets.
    rate = parent['optimizer']['param_groups'][3]['lr']
    config['train']['learning_rate'] = rate
    config['expanded_train_stage'] = dict(
        source_manifest_sha256=parent['protocol']['manifest_sha256'],
        source_updates=parent['parent_updates'] + parent['step'],
        source_epoch=parent['schedule']['epoch'],
        learning_rate_anchor=rate, coverage_reset=True)
    return config


def initialize_expanded_gan(trainer, parent):
    if trainer.config != expansion_config(parent):
        raise ValueError('Only the declared data expansion and LR anchor may change')
    if trainer.step or trainer.ledger.updates or trainer.schedule.cursor:
        raise ValueError('Dataset transfer requires a fresh coverage ledger')
    if trainer.mode != 'gan' or parent['protocol']['mode'] != 'gan':
        raise ValueError('Trained GAN parent required')
    if any(trainer.protocol[k] != parent['protocol'][k] for k in ('center', 'context')):
        raise ValueError('Context/grid cannot change')
    if trainer.data.digest == parent['protocol']['manifest_sha256']:
        raise ValueError('This transition requires the expanded train manifest')
    if trainer.config.get('standard_adversarial_diagnostic', {}).get('gan') is not True:
        raise ValueError('Standard MPD/MSD required')
    trainer.model = AlignedExcitedAnonymizer(trainer.model, trainer.data.hop).to(trainer.device)
    trainer.model.load_state_dict(parent['model'], strict=True)
    trainer.optimizer.add_param_group(dict(params=trainer.model.excitation_projection.parameters(),
        lr_scale=1., lr=trainer.settings['learning_rate']))
    trainer.optimizer.load_state_dict(parent['optimizer'])
    trainer.scaler.load_state_dict(parent['scaler'])
    trainer.bank = None
    trainer.d_optimizer = None
    trainer.bank = StandardDiscriminatorBank().to(trainer.device)
    trainer.bank.load_state_dict(parent['discriminator'], strict=True)
    trainer.d_optimizer = torch.optim.AdamW(trainer.bank.parameters(),
        lr=trainer.settings['learning_rate'], betas=trainer.settings['betas'])
    trainer.d_optimizer.load_state_dict(parent['d_optimizer'])
    trainer.d_scaler.load_state_dict(parent['d_scaler'])
    trainer.stft = CycleSTFTLoss(trainer.settings['stft_resolutions'], 0.).to(trainer.device)
    trainer.data = AlignedCoverageDataset(trainer.data.manifest_path, trainer.config,
        trainer.center, trainer.context)
    trainer.parent_updates = parent['parent_updates'] + parent['step']
    trainer.low_streak = parent['low_streak']
    trainer.overflow_retries = parent['overflow_retries']
    restore_rng(parent['rng'])
