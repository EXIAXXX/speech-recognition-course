"""Exact comparison of checkpoint trees including NumPy random-state arrays."""
import numpy as np
import torch


def checkpoint_state_equal(actual, expected):
    """Return a scalar bool; never coerce an array to its ambiguous truth value."""
    if isinstance(actual, torch.Tensor) or isinstance(expected, torch.Tensor):
        return (isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor)
            and actual.dtype == expected.dtype
            and torch.equal(actual.detach().cpu(), expected.detach().cpu()))
    if isinstance(actual, np.ndarray) or isinstance(expected, np.ndarray):
        return (isinstance(actual, np.ndarray) and isinstance(expected, np.ndarray)
            and actual.dtype == expected.dtype and np.array_equal(actual, expected))
    if isinstance(actual, dict) or isinstance(expected, dict):
        return (isinstance(actual, dict) and isinstance(expected, dict)
            and actual.keys() == expected.keys()
            and all(checkpoint_state_equal(actual[k], expected[k]) for k in actual))
    if isinstance(actual, (list, tuple)) or isinstance(expected, (list, tuple)):
        return (type(actual) is type(expected) and len(actual) == len(expected)
            and all(checkpoint_state_equal(a, b) for a, b in zip(actual, expected)))
    return bool(actual == expected)
