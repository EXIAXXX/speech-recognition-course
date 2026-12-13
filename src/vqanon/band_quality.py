"""Reference-aligned band levels; does not separate speech from artifacts."""
from __future__ import annotations

import numpy as np
from scipy.signal import stft


def band_comparison(reference, candidate, sample_rate=16000):
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.ndim != 1 or candidate.shape != reference.shape or len(reference) < 1024:
        raise ValueError('Use equal-length mono waveforms >=1024 samples')
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError('Nonfinite waveform')
    def spectrum(wave):
        return stft(wave, sample_rate, nperseg=400, noverlap=240, nfft=1024, boundary='zeros')
    freq, times, ref = spectrum(reference)
    _, _, est = spectrum(candidate)
    ref, est = np.abs(ref) ** 2, np.abs(est) ** 2
    power = ref.sum(0)
    active = power > max(1e-10, power.max() * 10 ** (-35 / 10))
    result = {}
    for lo, hi in [(0, 300), (300, 1000), (1000, 4000), (4000, 8001)]:
        band = (freq >= lo) & (freq < hi)
        difference = 10 * np.log10((est[band].sum(0) + 1e-12) / (ref[band].sum(0) + 1e-12))
        for part, mask in [('all', active), ('second_half', active & (times >= len(reference) / sample_rate / 2))]:
            result[f'band_{lo}_{hi}_level_difference_db_{part}'] = float(np.median(difference[mask])) if mask.any() else None
    return result
