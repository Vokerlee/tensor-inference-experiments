"""Independent replay conventions, with hand-derived expected answers."""

from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_observer_representations import prepared_descriptors, reconstruct_candidate


def test_integer_source_codes_reconstruct_small_negative_values_as_positive_zero():
    x = np.array([[1., -2. ** -9, 2. ** -9, 0.]], dtype=np.float32)
    q, se = reconstruct_candidate(x)
    np.testing.assert_array_equal(q, [[1., 0., 0., 0.]])
    np.testing.assert_array_equal(q.view(np.uint32)[0, 1:], [0, 0, 0])
    np.testing.assert_array_equal(se, [[-6]])


def test_independent_descriptor_replay_counts_exact_component_and_encoder_work():
    bank = np.zeros((128, 1), dtype=np.int32)
    bank[:63] = 1
    weighted, components, work = prepared_descriptors(bank, [0], 0)
    assert F(float(components[0, 0])) ** 2 >= 63
    assert components[0, 1] == 0 and weighted[0] >= components[0, 0]
    # Two63-code square reductions plus three encoder adds per coefficient.
    assert work['integer_square'] == 126
    assert work['integer_add'] == 2 * 62 + 3 * 63
    assert work['integer_bitop'] == 2 * 63 and work['convert_fp32'] == 2
