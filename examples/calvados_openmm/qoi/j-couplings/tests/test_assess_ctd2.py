"""Timestamp regression checks using the precision of actual XTC times."""

import importlib

import numpy as np
import pytest

assess = importlib.import_module("examples.calvados_openmm.qoi.j-couplings.assess_ctd2")


def test_full_pilot_float32_timestamps_keep_ten_ns_blocks():
    time_ps = np.arange(10001, dtype=np.float32) * 10
    time_ns, size = assess.time_blocks(time_ps, 10.0)
    assert size == 1000
    assert time_ns[-1] == 100.0
    assert time_ns[size] - time_ns[0] == 10.0
    with pytest.raises(ValueError, match="uniform increasing"):
        assess.time_blocks([0, 10, 30], 10.0)


def test_reference_comparison_allows_rounding_but_rejects_different_frames():
    reference = np.array([[6.9256553966, 5.9322286370]])
    selected = np.array([[6.9256535289, 5.9322305702]])
    assert assess.reference_precision_error(reference, selected) < 2e-6
    with pytest.raises(ValueError, match="reference values differ"):
        assess.reference_precision_error(reference, selected + 0.1)
