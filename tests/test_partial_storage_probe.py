from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from partial_storage_probe import Probe
from probe_bounded_ltx_refinement import metrics


def test_nonterminal_storage_only_and_independent_fp32_prefix_check():
    probe = Probe((1, 128))
    reference = np.zeros((1, 128), np.float32)
    for g, v in enumerate((2048, 1, 1)):
        weighted = np.full((1, 128), v, np.float32)
        reference = weighted.copy() if g == 0 else reference + weighted
        weighted.flags.writeable = reference.flags.writeable = False
        probe.consume(0, g, 3, weighted, reference)
    probe.finish_panel(0, np.zeros(128, np.float32))
    cases = {
        c["mode"]: c
        for c in probe.finish(
            reference, reference, reference, np.ones_like(reference), metrics
        )
    }
    assert cases["fp32"]["vs_fp32"]["sum_squared_error"] == 0
    assert cases["fp32"]["statistics"]["stored_vectors"] == 2
    assert cases["fp32"]["statistics"]["feedback_payload_write_bytes"] == 1024
    assert cases["fp16"]["statistics"]["feedback_payload_write_bytes"] == 512
    # First 2048 is stored exactly; the next tie 2049 rounds to2048. The
    # terminal +1 is not stored, so its final value is2049, not2048.
    assert cases["fp16"]["vs_fp32"]["sum_squared_error"] == 128
    assert len(cases["fp16"]["statistics"]["prefix_records"]) == 2


def test_single_group_has_no_feedback_storage_or_format_loss():
    probe = Probe((1, 128))
    x = np.full((1, 128), 70000, np.float32)
    probe.consume(0, 0, 1, x, x)
    probe.finish_panel(0, np.zeros(128, np.float32))
    cases = probe.finish(x, x, x, np.ones_like(x), metrics)
    assert all(
        c["status"] == "complete" and c["vs_fp32"]["sum_squared_error"] == 0
        for c in cases
    )
    assert all(c["statistics"]["stored_vectors"] == 0 for c in cases)


def test_overflow_is_recorded_and_other_storage_controls_continue():
    probe = Probe((1, 128))
    x = np.full((1, 128), 70000, np.float32)
    probe.consume(0, 0, 2, x, x)
    probe.consume(0, 1, 2, np.zeros_like(x), x)
    probe.finish_panel(0, np.zeros(128, np.float32))
    cases = {c["mode"]: c for c in probe.finish(x, x, x, np.ones_like(x), metrics)}
    assert cases["fp16"]["status"] == "unsupported-finite-range"
    assert cases["scaled-fp16"]["status"] == "complete"
