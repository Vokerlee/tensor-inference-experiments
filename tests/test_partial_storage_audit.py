import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_bounded_ltx_refinement import stored
from partial_storage_audit import Audit
from partial_storage_probe import Probe
from probe_bounded_ltx_refinement import metrics


def reference(values):
    probe = Probe((1, 128))
    baseline = None
    stream = []
    for g, v in enumerate(values):
        part = np.full((1, 128), v, np.float32)
        baseline = part.copy() if g == 0 else baseline + part
        stream.append((part, baseline.copy()))
        probe.consume(0, g, len(values), part, baseline)
    probe.finish_panel(0, np.zeros(128, np.float32))
    native = stored(baseline)
    expected = probe.finish(baseline, baseline, native, np.ones_like(baseline), metrics)
    return expected, stream, baseline, native


@pytest.mark.parametrize("values", [(2048, 1, 1), (70000, 0)])
def test_independent_recurrence_matches_completed_and_unsupported_modes(values):
    expected, stream, baseline, native = reference(values)
    audit = Audit(expected, baseline.shape)
    for g, (part, ref) in enumerate(stream):
        audit.consume(0, g, len(stream), part, ref)
    audit.finish_panel(0, np.zeros(128, np.float32))
    result = audit.finish(baseline, baseline, native, np.ones_like(baseline))
    assert result["output_words_checked"] == 128 * (3 if values[0] == 70000 else 4)


def test_changed_prefix_factor_is_rejected():
    expected, stream, baseline, _ = reference((2048, 1, 1))
    changed = copy.deepcopy(expected)
    next(c for c in changed if c["mode"] == "fp16")["statistics"]["prefix_records"][0][
        3
    ] += 1
    audit = Audit(changed, baseline.shape)
    with pytest.raises(AssertionError):
        audit.consume(0, 0, len(stream), *stream[0])


def test_changed_final_output_identity_is_rejected():
    expected, stream, baseline, native = reference((2048, 1, 1))
    next(c for c in expected if c["mode"] == "fp16")["output_identity"]["sha256"] = (
        "0" * 64
    )
    audit = Audit(expected, baseline.shape)
    for g, (part, ref) in enumerate(stream):
        audit.consume(0, g, len(stream), part, ref)
    audit.finish_panel(0, np.zeros(128, np.float32))
    with pytest.raises(AssertionError):
        audit.finish(baseline, baseline, native, np.ones_like(baseline))
