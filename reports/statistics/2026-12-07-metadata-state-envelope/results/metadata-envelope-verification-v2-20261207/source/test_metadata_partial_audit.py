from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from early_partial_audit import Audit
from early_partial_probe import Probe
from probe_bounded_ltx_refinement import metrics


def expected_case():
    p = Probe((1, 128), bound_source="metadata")
    s = SimpleNamespace(
        steps=np.ones((1, 1), np.float32),
        centers=np.zeros((1, 1), np.int16),
        refined=np.zeros((1, 1), bool),
    )
    ref = np.zeros((1, 128), np.float32)
    for g, v in enumerate((0, 1, 1)):
        x = np.full((1, 128), v, np.float32)
        ref = ref + x
        p.before_product(
            0, g, 3, s, np.ones((1, 256, 128), np.int8), np.ones(128, np.float32)
        )
        p.consume(0, g, 3, x, ref)
    p.finish_panel(0, np.zeros(128, np.float32))
    return p.finish(ref, ref, ref, np.ones_like(ref), metrics)


def check(expected):
    audit = Audit(expected, (1, 128))
    source = dict(
        steps=np.ones((1, 3), np.float32),
        centers=np.zeros((1, 3), np.int16),
        formats=np.zeros((1, 3), np.uint8),
    )
    ref = np.zeros((1, 128), np.float32)
    for g, v in enumerate((0, 1, 1)):
        x = np.full((1, 128), v, np.float32)
        ref = ref + x
        audit.before_product(
            0, g, 3, source, np.ones((256, 128), np.int8), np.ones(128, np.float32)
        )
        audit.consume(0, g, 3, x, ref)
    audit.finish_panel(0, np.zeros(128, np.float32))
    return audit.finish(ref, ref, ref, np.ones_like(ref))


def test_independent_zero_and_nonzero_metadata_feedback():
    assert check(expected_case()) == dict(
        output_words_checked=128, prefix_records_checked=2, unsupported=False
    )


@pytest.mark.parametrize("kind", ["envelope", "bytes", "observer"])
def test_metadata_audit_rejects_modified_envelope_or_service(kind):
    expected = deepcopy(expected_case())
    if kind == "envelope":
        expected["statistics"]["envelope_records"][1][2][0] += 1
    elif kind == "bytes":
        expected["statistics"]["feedback_metadata_write_bytes"] -= 2
    else:
        expected["statistics"]["old_state_range_observed_values"] = 128
    with pytest.raises(AssertionError):
        check(expected)
