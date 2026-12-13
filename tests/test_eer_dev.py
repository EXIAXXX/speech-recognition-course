import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("dev_evaluation", Path(__file__).resolve().parents[1] /
                                           "scripts/evaluate_anonymization_dev_20261125.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_eer_tied_scores_are_threshold_groups():
    for targets in ([True, False], [False, True]):
        assert module.eer(np.array(targets), np.array([.5, .5])) == .5


def test_eer_separable_and_reverse_order():
    assert module.eer(np.array([True, False]), np.array([1., 0.])) == 0
    assert module.eer(np.array([True, False]), np.array([0., 1.])) == 1
    with pytest.raises(ValueError):
        module.eer(np.array([True]), np.array([.5]))
