from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from early_partial_probe import Probe
from probe_bounded_ltx_refinement import metrics


def source(step=1):
    return SimpleNamespace(
        steps=np.full((1, 1), step, np.float32),
        centers=np.zeros((1, 1), np.int16),
        refined=np.zeros((1, 1), bool),
    )


def test_product_cannot_be_consumed_before_header_and_terminal_not_stored():
    p = Probe((1, 128))
    w = np.ones((1, 256, 128), np.int8)
    scale = np.ones(128, np.float32)
    x = np.full((1, 128), 0.25, np.float32)
    with pytest.raises(ValueError, match="pre-product"):
        p.consume(0, 0, 2, x, x)
    p.before_product(0, 0, 2, source(), w, scale)
    bound = p.pending[3].bound.copy()
    p.consume(0, 0, 2, x, x)
    assert np.all(bound > x.max())
    p.before_product(0, 1, 2, source(), w, scale)
    p.consume(0, 1, 2, x, x + x)
    p.finish_panel(0, np.zeros(128, np.float32))
    result = p.finish(x + x, x + x, x + x, np.ones_like(x), metrics)
    assert (
        result["status"] == "complete" and result["vs_fp32"]["sum_squared_error"] == 0
    )
    s = result["statistics"]
    assert s["stored_vectors"] == 1 and s["feedback_payload_write_bytes"] == 256
    assert s["feedback_metadata_write_bytes"] == 2
    assert (
        s["old_state_range_observed_values"]
        == s["new_state_range_observed_values"]
        == 0
    )
    assert s["weight_metadata_visit_bytes"] == 8


def test_prefetch_old_state_is_reduced_and_header_must_be_consumed():
    p = Probe((1, 128))
    w = np.ones((1, 256, 128), np.int8)
    scale = np.ones(128, np.float32)
    x = np.ones((1, 128), np.float32)
    p.before_product(0, 0, 3, source(), w, scale)
    with pytest.raises(ValueError, match="not consumed"):
        p.before_product(0, 0, 3, source(), w, scale)
    p.consume(0, 0, 3, x, x)
    p.before_product(0, 1, 3, source(), w, scale)
    assert p.statistics["old_state_range_observed_values"] == 128
    p.consume(0, 1, 3, -x, np.zeros_like(x))
    assert p.statistics["stored_vectors"] == 2


def test_infinite_bound_records_unsupported_without_raw_escape():
    p = Probe((1, 128))
    w = np.ones((1, 256, 128), np.int8)
    p.before_product(
        0, 0, 2, source(np.finfo(np.float32).max), w, np.ones(128, np.float32)
    )
    assert p.failure["stage"] == "prediction"
    assert p.statistics["feedback_payload_write_bytes"] == 0
