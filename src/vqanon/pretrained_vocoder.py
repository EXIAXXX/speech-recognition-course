"""Pinned external HiFi-GAN, ONLY for an explicitly separate vocoder diagnosis.

This is not the paper's conditional [10,4,4] generator. No downloaded Python
or YAML constructors are executed. The installed SpeechBrain implementation
is instantiated with the pinned repository's declared architecture.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import torch

from .common import ROOT, save_json
from .model_download import valid_file

REPOSITORY = 'speechbrain/tts-hifigan-libritts-16kHz'
REVISION = '4d32c6f19e7ff9316c5c56d7903d3d345ddcace4'
FILES = {
    'generator.ckpt': (55828077, 'sha256', '2d92a97446467ae5b7ec561df1b1103793a92f0cab40db0aab5e8fdb9721646d'),
    'hyperparams.yaml': (1030, 'gitsha1', '1a21f9c0d63e3c48fc16ff37314115940680800a'),
    'README.md': (3968, 'gitsha1', '4daa64d2ace82c010fae75f594f3aec7c4dae3c6'),
}
MEL_SETTINGS = {
    'sample_rate': 16000, 'n_fft': 1024, 'win_length': 1024,
    'hop_length': 256, 'n_mels': 80, 'f_min': 0., 'f_max': 8000.,
    'power': 1., 'normalized': False, 'norm': 'slaney', 'mel_scale': 'slaney',
    'center': True, 'pad_mode': 'reflect',
}


def ensure_pretrained_vocoder(folder: Path | None = None) -> Path:
    folder = folder or ROOT / 'data/models/vocoder_control' / REVISION
    folder.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
    for filename, (size, kind, digest) in FILES.items():
        destination = folder / filename
        if valid_file(destination, size, kind, digest):
            continue
        if destination.exists():
            raise ValueError(f'Existing model file failed integrity check; preserved: {destination}')
        url = f'{endpoint}/{REPOSITORY}/resolve/{REVISION}/{filename}?download=true'
        partial = folder / f'{filename}.download'
        for attempt in range(3):
            try:
                print(f'Downloading diagnostic vocoder {filename}: {size / 2**20:.1f} MiB', flush=True)
                request = urllib.request.Request(url, headers={'User-Agent': 'vqanon-vocoder-diagnostic/0.1'})
                with urllib.request.urlopen(request, timeout=30) as response, partial.open('wb') as handle:
                    total = 0
                    while block := response.read(512 * 1024):
                        total += len(block)
                        if total > size:
                            raise ValueError('Download larger than pinned file')
                        handle.write(block)
                if not valid_file(partial, size, kind, digest):
                    raise ValueError(f'Download integrity mismatch: {filename}')
                partial.replace(destination)
                print(f'Verified {filename}', flush=True)
                break
            except Exception:
                if attempt == 2:
                    raise
    save_json(folder / 'source.json', {
        'repository': REPOSITORY, 'revision': REVISION, 'endpoint': endpoint,
        'license_model_card': 'apache-2.0', 'verified_files': FILES,
        'role': 'external diagnostic vocoder, NOT paper conditional decoder',
    })
    return folder


def native_mel(wave: torch.Tensor) -> torch.Tensor:
    """Official 64ms/16ms amplitude Slaney log-Mel, not our 25ms/10ms Mel."""
    from torchaudio.transforms import MelSpectrogram
    if wave.ndim != 1 or wave.numel() < 1024 or not torch.isfinite(wave).all():
        raise ValueError('Use a finite mono waveform >=1024 samples')
    transform = MelSpectrogram(**MEL_SETTINGS).to(wave.device)
    return transform(wave.float()).clamp_min(1e-5).log()


def load_pretrained_vocoder(folder: Path, device: torch.device):
    from speechbrain.lobes.models.HifiGAN import HifiganGenerator
    for filename, spec in FILES.items():
        if not valid_file(folder / filename, *spec):
            raise ValueError(f'Unverified external model file: {filename}')
    model = HifiganGenerator(
        in_channels=80, out_channels=1, resblock_type='1',
        resblock_dilation_sizes=[[1, 3, 5]] * 3, resblock_kernel_sizes=[3, 7, 11],
        upsample_kernel_sizes=[16, 16, 4, 4], upsample_initial_channel=512,
        upsample_factors=[8, 8, 2, 2], inference_padding=5,
        cond_channels=0, conv_post_bias=True,
    )
    state = torch.load(folder / 'generator.ckpt', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.remove_weight_norm()
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def synthesize_native(model, wave: torch.Tensor) -> torch.Tensor:
    mel = native_mel(wave)
    return synthesize_mel(model, mel, wave.numel())


def decode_mel_differentiable(model, mel: torch.Tensor, samples: int) -> torch.Tensor:
    """Same pinned decoder/padding as inference, with gradients to [B,80,T] Mel."""
    import torch.nn.functional as F
    if mel.ndim != 3 or mel.size(1) != 80 or samples < 1:
        raise ValueError('Use [batch,80,frames] native Mel and positive length')
    padding = model.inference_padding
    padded = F.pad(mel, (padding, padding), mode='replicate') if padding else mel
    wave = model(padded)[:, 0]
    margin = padding * MEL_SETTINGS['hop_length']
    if margin:
        wave = wave[:, margin:-margin]
    if wave.size(-1) < samples:
        raise RuntimeError('Differentiable vocoder output shorter than requested')
    return wave[:, :samples]


@torch.inference_mode()
def synthesize_mel(model, mel: torch.Tensor, samples: int) -> torch.Tensor:
    """External diagnostic only; mel must follow this vocoder's native recipe."""
    if mel.ndim != 2 or mel.size(0) != 80 or not torch.isfinite(mel).all() or samples < 1:
        raise ValueError('Use finite native [80, frames] Mel and positive output length')
    output = model.inference(mel.unsqueeze(0), padding=True)[0, 0]
    # SpeechBrain's inference padding is not part of the utterance. Remove
    # both 5-frame margins explicitly; then discard the STFT final partial hop.
    margin = model.inference_padding * MEL_SETTINGS['hop_length']
    if margin:
        output = output[margin:-margin]
    if output.numel() < samples:
        raise RuntimeError('Vocoder output shorter than original audio')
    output = output[:samples]
    if not torch.isfinite(output).all():
        raise RuntimeError('Non-finite external-vocoder output')
    return output
