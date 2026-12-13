"""Separate explicit-F0 diagnostic; never load old80-bin Mel into128-bin NSF."""
from __future__ import annotations
import json
import math
import librosa
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from .common import ROOT
from .corpus import file_sha256
from .content_probe import sample_uniform

REVISION = '2a1028d486643d4964b04f3e7bd6321a1eb7da7b'
MODEL_SHA256 = 'd6dd28909d2a1a2dcf74b3e3aa0b82b48695b87979fdf41561940aeecd85c67f'
SR, HOP, FFT, BINS = 44100, 512, 2048, 128


def nsf_frame_count(samples16):
    if samples16 < 1:
        raise ValueError('Positive recording length required')
    return math.ceil(math.ceil(samples16 * SR / 16000) / HOP)


def load_nsf(device):
    from ._vendor.nsf_hifigan.env import AttrDict
    from ._vendor.nsf_hifigan.models import Generator
    folder = ROOT / 'data/models/pc_nsf_hifigan' / REVISION
    metadata = json.loads((folder / 'source.json').read_text(encoding='utf-8'))
    for name in ['config.json', 'model.ckpt']:
        assert file_sha256(folder / name) == metadata['files'][name]['sha256']
    assert file_sha256(folder / 'model.ckpt') == MODEL_SHA256
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    assert (config['sampling_rate'], config['hop_size'], config['n_fft'], config['num_mels']) == (SR, HOP, FFT, BINS)
    model = Generator(AttrDict(config))
    weights = torch.load(folder / 'model.ckpt', map_location='cpu', weights_only=True)
    model.load_state_dict(weights['generator'], strict=True)
    model.remove_weight_norm()
    return model.to(device).eval().requires_grad_(False)


def nsf_mel(wave16):
    """Upstream Slaney amplitude-ln Mel with reflect pad, center=False.

    Pad only the final partial hop so output can preserve recording duration.
    Physical frame centers are(j+.5)*512/44100, not the old j*256/16000.
    """
    if wave16.ndim != 1 or wave16.numel() < 1024 or not torch.isfinite(wave16).all():
        raise ValueError('Finite16k mono waveform required')
    wave = AF.resample(wave16.float(), 16000, SR)
    frames = math.ceil(wave.numel() / HOP)
    wave = F.pad(wave, (0, frames * HOP - wave.numel()))
    padded = F.pad(wave[None, None], ((FFT-HOP)//2, (FFT-HOP+1)//2), mode='reflect')[0]
    spec = torch.stft(padded, FFT, hop_length=HOP, win_length=FFT,
        window=torch.hann_window(FFT, device=wave.device), center=False, return_complex=True).abs()[0]
    basis = torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=FFT, n_mels=BINS, fmin=40, fmax=16000)).to(wave)
    result = (basis @ spec).clamp_min(1e-5).log()
    assert result.size(-1) == frames
    return result


def sample_nsf(value, source_hop16, frames, source_offset16=0.):
    """Use16k-sample units for all timestamp interpolation."""
    step = HOP * 16000 / SR
    return sample_uniform(value, source_hop16, frames, destination_hop=step,
                          offset=source_offset16 - step/2)


def nsf_conditions(data, frames):
    # Shift the uniform helper to the new half-hop frame centers explicitly.
    source = data['prosody']
    uv = (source[:1] > 0).to(source)
    support = sample_nsf(uv, 160, frames)
    log_f0 = sample_nsf(source[:1] * uv, 160, frames) / support.clamp_min(1e-8)
    position = ((torch.arange(frames, device=source.device) + .5) * HOP / SR / .010)
    nearest = (position + .5).long().clamp_max(source.size(-1)-1)
    voiced = uv[:, nearest]
    log_f0 = torch.where(voiced.bool(), log_f0, 0.)
    f0 = torch.where(voiced[0].bool(), log_f0[0].exp(), 0.)
    energy = sample_nsf(data['energy'][None], 160, frames).clamp_min(1e-6).log()
    relative = sample_nsf(source[1:2], 160, frames).clamp_min(0).log1p()
    return torch.cat((log_f0 / 6., relative, energy, voiced), dim=0), f0


def decode_nsf(model, mel, f0, samples16):
    if mel.ndim != 2 or mel.size(0) != BINS or f0.shape != (mel.size(-1),):
        raise ValueError('NSF requires128bin Mel and matching Hz F0')
    if not torch.isfinite(mel).all() or not torch.isfinite(f0).all():
        raise ValueError('Non-finite NSF inputs')
    output = model(mel[None], f0[None])[0, 0]
    output = AF.resample(output, SR, 16000)
    if output.numel() < samples16:
        raise RuntimeError('NSF output shorter than input')
    return output[:samples16]
