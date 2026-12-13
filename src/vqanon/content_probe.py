"""Auxiliary acoustic probes, independent of the paper's waveform generator."""
from __future__ import annotations

import torch
from torch import nn


def sample_uniform(value, source_hop, frames, destination_hop=256, offset=0.):
    """Resample feature timestamps without stretching the utterance endpoints."""
    if value.ndim != 2 or source_hop <= 0 or frames < 1 or value.size(-1) < 1:
        raise ValueError('Use [channels,time], positive hops and frame count')
    positions = ((torch.arange(frames, device=value.device) * destination_hop - offset) / source_hop)
    positions = positions.clamp(0, value.size(-1) - 1)
    left = positions.long()
    right = (left + 1).clamp_max(value.size(-1) - 1)
    fraction = positions - left
    return value[:, left] * (1 - fraction) + value[:, right] * fraction


def sample_prosody_masked(value, source_hop, frames, destination_hop=256):
    """Diagnostic alternative: interpolate log pitch within voiced support only.

    Zero is an unvoiced marker, not log(1 Hz). Nearest-neighbour voicing keeps
    boundaries discrete; energy retains the existing linear interpolation.
    This is opt-in and does not change the old checkpoint's input convention.
    """
    if value.ndim != 2 or value.size(0) != 2:
        raise ValueError('Use [log F0, energy] with shape [2,time]')
    result = sample_uniform(value, source_hop, frames, destination_hop)
    voiced = (value[:1] > 0).to(value.dtype)
    support = sample_uniform(voiced, source_hop, frames, destination_hop)
    weighted = sample_uniform(value[:1] * voiced, source_hop, frames, destination_hop)
    position = (torch.arange(frames, device=value.device) * destination_hop / source_hop)
    nearest = (position + .5).long().clamp_max(value.size(-1) - 1)
    pitch = torch.where(voiced[:, nearest].bool(), weighted / support.clamp_min(1e-8), 0.)
    return torch.cat((pitch, result[1:]), dim=0)


class NativeMelProbe(nn.Module):
    """Small, train-only supervised readout of frozen VQ codes and conditions."""
    def __init__(self, content_dim=256, speaker_dim=192, width=256):
        super().__init__()
        self.input = nn.Conv1d(content_dim + 2 + speaker_dim, width, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.GELU(), nn.Conv1d(width, width, 5, padding=2),
            nn.GELU(), nn.Conv1d(width, width, 1)) for _ in range(3)])
        self.output = nn.Conv1d(width, 80, 1)

    def forward(self, content, prosody, speaker):
        value = self.input(torch.cat((content, prosody,
            speaker.unsqueeze(-1).expand(-1, -1, content.size(-1))), dim=1))
        for block in self.blocks:
            value = value + block(value)
        return self.output(value)


class HarmonicNativeMelProbe(NativeMelProbe):
    """Explicit F0 harmonic detail for the auxiliary native-Mel decoder only."""
    def __init__(self, content_dim=256, speaker_dim=192, width=256):
        super().__init__(content_dim, speaker_dim, width)
        import librosa
        basis = librosa.filters.mel(sr=16000, n_fft=1024, n_mels=80, fmin=0, fmax=8000)
        self.register_buffer('harmonic_mel_basis', torch.from_numpy(basis))
        self.register_buffer('target_scale', torch.ones(1, 80, 1))
        # Zero initialization preserves the parent model's exact output at start.
        self.harmonic_gain = nn.Parameter(torch.zeros(1, 80, 1))

    def harmonic_detail(self, prosody):
        import torch.nn.functional as F
        with torch.no_grad():
            log_f0 = prosody[:, 0].float() * 6.
            voiced = (log_f0 >= torch.log(log_f0.new_tensor(50.))) & (log_f0 <= torch.log(log_f0.new_tensor(600.)))
            f0 = log_f0.exp().clamp(50., 600.)
            frequency = torch.arange(513, device=f0.device).float() * (16000 / 1024)
            # Nearest-harmonic Hann-like peaks, amplitude slope 1/harmonic.
            harmonic = (frequency.view(1, 1, -1) / f0.unsqueeze(-1)).round().clamp_min(1.)
            distance = frequency.view(1, 1, -1) - harmonic * f0.unsqueeze(-1)
            spectrum = torch.exp(-.5 * (distance / 10.5).square()) / harmonic + .0001
            mel = torch.log(torch.matmul(spectrum, self.harmonic_mel_basis.T).clamp_min(1e-5)).transpose(1, 2)
            smooth = F.avg_pool1d(F.pad(mel.transpose(1, 2).reshape(-1, 1, 80), (4, 4), mode='replicate'), 9, stride=1)
            smooth = smooth.view(mel.size(0), mel.size(2), 80).transpose(1, 2)
            return (mel - smooth).clamp(-3., 3.) * voiced.unsqueeze(1)

    def forward(self, content, prosody, speaker):
        prediction = super().forward(content, prosody, speaker)
        return prediction + self.harmonic_detail(prosody) / self.target_scale * self.harmonic_gain.tanh()


def aligned_crop(example, start_native, frames=80):
    """80ms-aligned crops keep the 20ms encoder and 16ms target grids fixed."""
    if start_native < 0 or start_native % 5 or frames % 5:
        raise ValueError('Native offsets and lengths must be multiples of five frames')
    start = start_native * 256 // 160
    source_frames = frames * 256 // 160
    mel = example['mel'][:, start:start + source_frames]
    target = example['target'][:, start_native:start_native + frames]
    if mel.size(-1) != source_frames or target.size(-1) != frames:
        raise ValueError('Crop exceeds source or target length')
    pro = sample_uniform(example['prosody'][:, start:start + source_frames], 160, frames)
    pro = torch.stack((pro[0] / 6., torch.log1p(pro[1].clamp_min(0))))
    return mel, pro, target, example['speaker']


def spectral_losses(predicted, target, mean, std, dynamics=False):
    """Preserve transitions and frame energy alongside the ordinary Mel fit."""
    import torch.nn.functional as F
    normalized = (target - mean) / std
    mel = F.l1_loss(predicted, normalized)
    if not dynamics:
        zero = mel.new_zeros(())
        return mel, {'mel_l1': mel, 'temporal_l1': zero, 'energy_l1': zero}
    # Adjacent-frame and 64ms differences penalize smoothing of onsets and stress.
    differences = [F.l1_loss(predicted[..., lag:] - predicted[..., :-lag],
        normalized[..., lag:] - normalized[..., :-lag]) for lag in (1, 4)]
    temporal = torch.stack(differences).mean()
    # Log L2 magnitude across Mel bands, no loudness normalization or source copy.
    estimate = predicted * std + mean
    estimated_energy = .5 * torch.logsumexp(2 * estimate, dim=1)
    reference_energy = .5 * torch.logsumexp(2 * target, dim=1)
    energy = F.l1_loss(estimated_energy, reference_energy)
    return mel + .5 * temporal + .25 * energy, {'mel_l1': mel, 'temporal_l1': temporal, 'energy_l1': energy}


def spectral_update(content, head, optimizer, mel, prosody, speaker, target, mean, std, dynamics=False,
                    vocoder=None, stft_fn=None, periodicity_fn=None, reference_wave=None,
                    discriminator=None, discriminator_optimizer=None, naturalness_weight=0., periodicity_weight=.5,
                    loss_context=0, frequency_detail_weight=0.):
    """Auxiliary frequency fit, optionally supervised through a frozen vocoder."""
    import torch.nn.functional as F
    if discriminator is not None and vocoder is None:
        raise ValueError('Naturalness supervision requires a differentiable vocoder')
    if not 0 <= periodicity_weight <= 1:
        raise ValueError('Use a bounded periodicity weight')
    if loss_context < 0 or loss_context * 2 >= target.size(-1) or (loss_context and vocoder is not None):
        raise ValueError('Use valid spectral-only context margins')
    quantizer = content.quantizer
    quantizer.begin_update(enabled=any(p.requires_grad for p in content.net.parameters()))
    optimizer.zero_grad(set_to_none=True)
    try:
        codes, vq, stats = content(mel)
        codes = torch.stack([sample_uniform(z, 320, target.size(-1), offset=80.) for z in codes])
        prediction = head(codes, prosody, speaker)
        estimate_for_loss = prediction[..., loss_context:-loss_context] if loss_context else prediction
        target_for_loss = target[..., loss_context:-loss_context] if loss_context else target
        objective, losses = spectral_losses(estimate_for_loss, target_for_loss, mean, std, dynamics)
        if frequency_detail_weight:
            from .conditioned_probe import harmonic_contrast_loss
            detail = harmonic_contrast_loss(estimate_for_loss, target_for_loss, mean, std)
            objective = objective + frequency_detail_weight * detail
            losses['frequency_detail_l1'] = detail
        if vocoder is not None:
            from .pretrained_vocoder import decode_mel_differentiable
            if stft_fn is None or periodicity_fn is None or reference_wave is None:
                raise ValueError('Waveform training requires aligned references and both losses')
            predicted_wave = decode_mel_differentiable(vocoder, (prediction * std + mean).clamp_min(-11.512925), reference_wave.size(-1))
            # Ignore the crop boundaries replicated for the vocoder's context.
            stft, _ = stft_fn(predicted_wave[:, 1024:-1024], reference_wave[:, 1024:-1024])
            periodicity = periodicity_fn(predicted_wave, reference_wave, prosody)
            objective = objective + stft + periodicity_weight * periodicity
            losses.update(stft=stft, periodicity=periodicity)
            if discriminator is not None:
                adversarial, matching, discriminator_loss = waveform_naturalness(
                    discriminator, discriminator_optimizer, predicted_wave[:, 1024:-1024], reference_wave[:, 1024:-1024])
                objective = objective + naturalness_weight * (.5 * adversarial + 2. * matching)
                losses.update(adversarial=adversarial, feature_matching=matching, discriminator=discriminator_loss)
        loss = objective + vq
        if not torch.isfinite(loss) or float(vq.detach()) > 10 or float(stats['encoder_rms']) > 2:
            raise RuntimeError('Unstable spectral content training')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(content.net.parameters(), 10., error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(head.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()
        quantizer.commit_update()
    except Exception:
        quantizer.discard_update()
        raise
    return {**{k: float(v.detach()) for k, v in losses.items()}, 'vq': float(vq.detach()),
        **{k: float(stats[k]) for k in ('perplexity', 'active_codes', 'encoder_rms')}}


def waveform_naturalness(discriminator, optimizer, prediction, reference):
    """LSGAN and mean feature matching; frozen critic during generator backward.

    The returned feature loss matches aligned real utterances, and averages
    over every layer/critic rather than growing with the number of critics.
    Call again to re-enable critic gradients for its next update.
    """
    import torch.nn.functional as F
    if optimizer is None:
        raise ValueError('Discriminator requires its own optimizer')
    discriminator.requires_grad_(True)
    optimizer.zero_grad(set_to_none=True)
    real_results = discriminator(reference.detach())
    fake_results = discriminator(prediction.detach())
    d_loss = torch.stack([(1 - real.float()).square().mean() + fake.float().square().mean()
        for (real, _), (fake, _) in zip(real_results, fake_results)]).mean()
    if not torch.isfinite(d_loss):
        raise RuntimeError('Nonfinite naturalness discriminator')
    d_loss.backward()
    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 10., error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    discriminator.requires_grad_(False)
    with torch.no_grad():
        real_results = discriminator(reference.detach())
    fake_results = discriminator(prediction)
    adversarial = torch.stack([(1 - score.float()).square().mean() for score, _ in fake_results]).mean()
    matching = torch.stack([F.l1_loss(fake.float(), real.float())
        for (_, real_features), (_, fake_features) in zip(real_results, fake_results)
        for real, fake in zip(real_features, fake_features)]).mean()
    return adversarial, matching, d_loss.detach()
