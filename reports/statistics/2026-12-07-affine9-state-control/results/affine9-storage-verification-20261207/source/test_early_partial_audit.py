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


def fixture():
    p = Probe((1, 128))
    w = np.ones((1, 256, 128), np.int8)
    scale = np.ones(128, np.float32)
    source = SimpleNamespace(
        steps=np.ones((1, 1), np.float32),
        centers=np.zeros((1, 1), np.int16),
        refined=np.zeros((1, 1), bool),
    )
    reference = np.zeros((1, 128), np.float32)
    for g, v in enumerate((2048, 1, 1)):
        x = np.full((1, 128), v, np.float32)
        reference = reference + x
        p.before_product(0, g, 3, source, w, scale)
        p.consume(0, g, 3, x, reference)
    p.finish_panel(0, np.zeros(128, np.float32))
    result = p.finish(reference, reference, reference, np.ones_like(reference), metrics)
    return result, reference


def replay(expected):
    audit = Audit(expected, (1, 128))
    ref = np.zeros((1, 128), np.float32)
    source = dict(
        steps=np.ones((1, 3), np.float32),
        centers=np.zeros((1, 3), np.int16),
        formats=np.zeros((1, 3), np.uint8),
    )
    for g, v in enumerate((2048, 1, 1)):
        x = np.full((1, 128), v, np.float32)
        ref = ref + x
        audit.before_product(
            0, g, 3, source, np.ones((256, 128), np.int8), np.ones(128, np.float32)
        )
        audit.consume(0, g, 3, x, ref)
    audit.finish_panel(0, np.zeros(128, np.float32))
    return audit.finish(ref, ref, ref, np.ones_like(ref))


def test_independent_early_header_and_stored_recurrence():
    expected, _ = fixture()
    result = replay(expected)
    assert result == dict(
        output_words_checked=128, prefix_records_checked=2, unsupported=False
    )


@pytest.mark.parametrize("kind", ["header", "factor", "output"])
def test_independent_audit_rejects_modified_evidence(kind):
    expected = deepcopy(fixture()[0])
    if kind == "header":
        expected["statistics"]["header_records"][0][2][0] += 1
    elif kind == "factor":
        expected["statistics"]["prefix_records"][0][3] += 1
    else:
        expected["output_identity"]["sha256"] = "0" * 64
    with pytest.raises(AssertionError):
        replay(expected)
