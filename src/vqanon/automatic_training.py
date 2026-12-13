"""Explicit automatic-continuation decisions, separate from human acceptance."""
import math


def _in_range(value, minimum, maximum):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) and minimum <= value <= maximum)


def continuation_decision(evaluation, independent_pitch):
    """Keep existing fit checks and require independent pitch + complete dev32.

    Reused dev32 is a development screen, never an unbiased test benchmark.
    Returning 'needs_listening' does not mark audio or anonymity as accepted.
    """
    if evaluation.get('complete') is not True:
        raise ValueError('Automatic continuation requires a complete evaluation report')
    failures = list(evaluation['failures'])
    train = evaluation['panels']['train_probe']
    if train.get('utterances') != 8 or train.get('unscored_utterances') != 0 or not _in_range(train.get('wer'), 0, .30):
        failures.append('fixed train8 complete WER <= .30')
    tracks = independent_pitch['items']
    by_id = {r['utterance']: r['pyin'] for r in tracks}
    if len(tracks) != 2 or set(by_id) != {1, 2}:
        raise ValueError('Exactly two fixed independent pitch probes are required')
    for index in (1, 2):
        pitch = by_id[index]
        if pitch.get('pitch_measurement_coverage_sufficient') is not True:
            failures.append(f'train{index} independent pitch coverage')
        if not _in_range(pitch.get('reference_voiced_recall'), .85, 1):
            failures.append(f'train{index} independent voiced recall >= .85')
        if not _in_range(pitch.get('pitch_correlation'), .8, 1):
            failures.append(f'train{index} independent pitch correlation >= .8')
        if not _in_range(pitch.get('pitch_range_ratio'), .8, 1.25):
            failures.append(f'train{index} independent pitch range .8..1.25')
    dev = evaluation['panels']['fresh_dev']
    if dev.get('utterances') != 32 or dev.get('unscored_utterances') != 0 or not _in_range(dev.get('wer'), 0, .30):
        failures.append('complete development32 WER <= .30')
    return dict(action='continue_training' if failures else 'needs_listening',
        failures=list(dict.fromkeys(failures)), automatic_screen_passed=not failures,
        quality_accepted=False, anonymization_accepted=False, test_opened=False)
