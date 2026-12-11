"""The recorded POT exponent must describe the actual all-zero group scale."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_receiver_witness_headroom import quantize
from probe_conditional_moment_headroom import collect


def test_all_zero_group_has_actual_unit_scale_exponent():
    for bits in (4, 6, 8):
        values, exponent = quantize(np.zeros((2, 256)), bits, 1)
        assert np.all(values == 0) and exponent.tolist() == [[0], [0]]


def test_zero_moment_group_keeps_unit_exponent_and_conservative_bias_cap():
    moment = collect(np.zeros((1, 256)), np.ones((2, 256)), np.full(256, 2.), 8)
    assert moment["exponents"].tolist() == [[0]]
    assert moment["group_variance"].tolist() == [[0]]
    assert moment["bias_output_squared"].tolist() == [0]
    assert moment["bias_cap"].tolist() == [[256 / 256**2]]
