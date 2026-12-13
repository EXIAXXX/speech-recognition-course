"""Matched-frame transient measurements, not automatic perceptual acceptance."""
from __future__ import annotations

import numpy as np


def transient_comparison(reference, candidate, sample_rate=16000):
    reference, candidate = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if reference.ndim != 1 or reference.shape != candidate.shape or len(reference) < 1024:
        raise ValueError('Use equal-length mono waveforms >=1024 samples')
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError('Nonfinite waveform')
    hop, window = round(.01 * sample_rate), round(.04 * sample_rate)
    frames = lambda wave: np.lib.stride_tricks.sliding_window_view(wave, window)[::hop]
    ref, est = frames(reference), frames(candidate)
    ref_rms = np.sqrt(np.mean(ref ** 2, axis=1))
    active = ref_rms > max(1e-4, ref_rms.max() * 10 ** (-35 / 20))
    result = {'peak': float(np.abs(candidate).max()), 'clipped_fraction': float(np.mean(np.abs(candidate) >= .999)),
        'samples': len(candidate), 'active_frames': int(active.sum())}
    estimates = {}
    for label, values in [('reference', ref), ('output', est)]:
        power = np.mean(values ** 2, axis=1).clip(1e-12)
        rms = np.sqrt(power)
        measurements = {'crest': np.abs(values).max(axis=1) / rms,
            'kurtosis': np.mean(values ** 4, axis=1) / power ** 2,
            'step_over_rms': np.abs(np.diff(values, axis=1)).max(axis=1) / rms}
        estimates[label] = measurements
        for part, mask in [('all', active), ('first_half', active & (np.arange(len(ref)) < len(ref) / 2)),
                           ('second_half', active & (np.arange(len(ref)) >= len(ref) / 2))]:
            if mask.sum():
                result.update({f'{label}_{key}_p95_{part}': float(np.percentile(value[mask], 95))
                    for key, value in measurements.items()})
    # Times are review candidates, not labels of artificial clicks or plosives.
    excess = estimates['output']['crest'] - estimates['reference']['crest']
    selected = []
    for index in np.argsort(np.where(active, excess, -np.inf))[::-1]:
        seconds = (index * hop + window / 2) / sample_rate
        if np.isfinite(excess[index]) and all(abs(seconds - previous) > .15 for previous in selected):
            selected.append(float(seconds))
        if len(selected) == 5:
            break
    result['largest_relative_crest_review_times_seconds'] = selected
    return result
