"""Reference-aligned engineering prosody diagnostics, not perceptual scores."""
from __future__ import annotations

import numpy as np


def envelope_db(wave, sample_rate=16000, hop=160):
    wave = np.asarray(wave, dtype=np.float64)
    if wave.ndim != 1 or not np.isfinite(wave).all() or len(wave) < 400:
        raise ValueError('Use finite mono audio of at least 400 samples')
    size = round(.025 * sample_rate)
    padded = np.pad(wave, (size // 2, size // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop][:len(wave) // hop]
    return 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=-1)).clip(1e-6))


def energy_comparison(reference, candidate):
    if len(reference) != len(candidate):
        raise ValueError('Reference and candidate must have equal lengths')
    ref, est = envelope_db(reference), envelope_db(candidate)
    # Reference-defined speech mask, shared across candidates. Not a VAD benchmark.
    active = ref > max(-60., float(ref.max()) - 35.)
    x, y = ref[active], est[active]
    if len(x) < 3:
        raise ValueError('Reference has insufficient active speech')
    width = lambda z: float(np.percentile(z, 90) - np.percentile(z, 10))
    correlation = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-6 and np.std(y) > 1e-6 else None
    return {'reference_active_dynamic_range_db': width(x), 'output_active_dynamic_range_db': width(y),
        'dynamic_range_ratio': width(y) / max(width(x), 1e-6), 'energy_envelope_correlation': correlation,
        'active_median_level_difference_db': float(np.median(y - x)),
        'reference_mask_frames': int(active.sum()), 'frames': len(ref)}


def pitch_comparison(reference_f0, candidate_f0):
    reference_f0, candidate_f0 = np.asarray(reference_f0), np.asarray(candidate_f0)
    if reference_f0.shape != candidate_f0.shape:
        raise ValueError('Pitch tracks must align')
    voiced = np.isfinite(reference_f0) & (reference_f0 > 0)
    predicted_voiced = np.isfinite(candidate_f0) & (candidate_f0 > 0)
    joint = voiced & predicted_voiced
    result = {'reference_voiced_frames': int(voiced.sum()), 'output_voiced_frames': int(predicted_voiced.sum()),
        'joint_voiced_frames': int(joint.sum()),
        'reference_voiced_recall': float(joint.sum() / max(1, voiced.sum()))}
    coverage_sufficient = joint.sum() >= 30 and joint.sum() >= .3 * voiced.sum()
    result['pitch_measurement_coverage_sufficient'] = bool(coverage_sufficient)
    if not coverage_sufficient:
        return {**result, 'pitch_correlation': None, 'pitch_range_ratio': None}
    ref, est = 12 * np.log2(reference_f0[joint]), 12 * np.log2(candidate_f0[joint])
    ref_range = float(np.percentile(ref, 90) - np.percentile(ref, 10))
    est_range = float(np.percentile(est, 90) - np.percentile(est, 10))
    return {**result, 'reference_pitch_range_semitones': ref_range, 'output_pitch_range_semitones': est_range,
        'pitch_range_ratio': est_range / max(.01, ref_range),
        'pitch_correlation': float(np.corrcoef(ref, est)[0, 1]) if np.std(ref) > .001 and np.std(est) > .001 else None,
        'median_pitch_shift_semitones': float(np.median(est - ref)),
        'centered_pitch_error_semitones': float(np.median(np.abs((est - np.median(est)) - (ref - np.median(ref)))))}
