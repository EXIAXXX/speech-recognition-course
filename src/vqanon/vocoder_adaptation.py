"""Paired decoder adaptation on frozen predicted Mel, separate from acoustic training."""
from __future__ import annotations

import torch
import torch.nn.functional as F
import os

from .pretrained_vocoder import decode_mel_differentiable


def configure_decoder_precision():
    """Prevent SpeechBrain import from silently enabling global TF32 later."""
    disabled = {v for v in os.environ.get('SB_DISABLE_QUIRKS', '').split(',') if v}
    os.environ['SB_DISABLE_QUIRKS'] = ','.join(sorted(disabled | {'allow_tf32'}))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def paired_crop(example, start, frames=32, context=24, oracle=False):
    """Native-grid context for the generator; central waveform alone is supervised."""
    if start < context or start + frames + context > example['predicted'].size(-1):
        raise ValueError('Keep both complete native-grid context margins')
    if example['wave'].numel() < (start + frames) * 256:
        raise ValueError('Reference does not cover the supervised samples')
    value = example['native'] if oracle else example['predicted']
    return value[:, start-context:start+frames+context], example['wave'][start*256:(start+frames)*256]


def adaptation_update(generator, discriminator, g_optimizer, d_optimizer, mel_transform, stft,
                      mel, reference, context=24, gan_weight=1.):
    """Standard paired LSGAN + feature matching + native Mel + MR-STFT.

    Both acoustic codes and Mel inputs are detached; only this decoder changes.
    The critic receives generated/real *central* waveforms with identical crops.
    There is no source-sample mixture, postfilter or single-lag pitch objective.
    """
    if mel.requires_grad or reference.requires_grad or not 0 <= gan_weight <= 1:
        raise ValueError('Only train the decoder with bounded adversarial weight')
    g_optimizer.zero_grad(set_to_none=True)
    wave = decode_mel_differentiable(generator, mel, mel.size(-1) * 256)
    wave = wave[:, context * 256:-context * 256] if context else wave
    if wave.shape != reference.shape:
        raise ValueError('Decoder context is not aligned to the supervised waveform')
    discriminator.requires_grad_(True)
    d_optimizer.zero_grad(set_to_none=True)
    real = discriminator(reference)
    fake = discriminator(wave.detach())
    d_loss = torch.stack([(1 - r).square().mean() + f.square().mean() for (r, _), (f, _) in zip(real, fake)]).sum()
    if not torch.isfinite(d_loss):
        raise RuntimeError('Nonfinite decoder discriminator')
    d_loss.backward()
    d_norm = torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 10., error_if_nonfinite=True)
    d_optimizer.step()
    d_optimizer.zero_grad(set_to_none=True)
    discriminator.requires_grad_(False)
    with torch.no_grad():
        real = discriminator(reference)
        target_mel = mel_transform(reference).clamp_min(1e-5).log()
    fake = discriminator(wave)
    adversarial = torch.stack([(1 - f).square().mean() for f, _ in fake]).sum()
    matching = torch.stack([F.l1_loss(f, r) for (_, rf), (_, ff) in zip(real, fake)
        for r, f in zip(rf, ff)]).sum()
    mel_loss = F.l1_loss(mel_transform(wave).clamp_min(1e-5).log(), target_mel)
    stft_loss, _ = stft(wave, reference)
    objective = 45 * mel_loss + stft_loss + gan_weight * (adversarial + 2 * matching)
    if not torch.isfinite(objective):
        raise RuntimeError('Nonfinite paired decoder objective')
    objective.backward()
    g_norm = torch.nn.utils.clip_grad_norm_(generator.parameters(), 10., error_if_nonfinite=True)
    g_optimizer.step()
    return {'mel_l1': float(mel_loss.detach()), 'stft': float(stft_loss.detach()),
        'adversarial': float(adversarial.detach()), 'feature_matching': float(matching.detach()),
        'discriminator': float(d_loss.detach()), 'g_gradient_norm': float(g_norm), 'd_gradient_norm': float(d_norm),
        'gan_weight': gan_weight, 'vq': 0., 'peak': float(wave.detach().abs().max())}
