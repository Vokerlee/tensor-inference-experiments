"""Full channels/groups, bias-once retirement and a genuine FP32-prefix trap."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from probe_spatial_affine_winograd import quantize
from probe_spatial_digit_quality import (
    dense_integer_control,
    error_record,
    execute_operator,
    scale_group,
)
from probe_spatial_winograd_digits import screen_group
from spatial_digit_execution import assemble_tiles, direct_outputs, direct_partials


def test_complete_multi_group_outputs_and_partial_n_panel_apply_bias_once():
    rng = np.random.default_rng(413)
    patches = rng.normal(size=(1, 384, 6, 6)).astype(np.float32)
    weights = (rng.normal(size=(131, 384, 3, 3)) * 0.03125).astype(np.float32)
    patches[:, 256:] *= 0.0625
    bias = np.linspace(-2, 3, 131, dtype=np.float32)
    work = []
    for group, start in enumerate(range(0, 384, 256)):
        source, se = quantize(patches[:, start : start + 256], (1, 2, 3), 8)
        wc, we = quantize(weights[:, start : start + 256], (1, 2, 3), 8)
        rows, _ = screen_group(source, wc)
        for row in rows:
            row.update(
                group=group,
                source_code_identity=array_identity(source),
                weight_code_identity=array_identity(wc),
                source_exponent_identity=array_identity(se),
                weight_exponent_identity=array_identity(we),
            )
        work.extend(rows)
    records, arrays = execute_operator(
        patches, weights, bias, work, ["none", "dc", "planes"]
    )
    assert len(records) == 6 and arrays["integer_group_outputs"].shape == (
        2,
        4,
        131,
        2,
        2,
    )
    expected = np.zeros((4, 131, 2, 2), np.float32)
    for group in range(2):
        expected += scale_group(
            arrays["integer_group_outputs"][group],
            np.repeat(arrays["source_exponents"][group], 4),
            arrays["weight_exponents"][group],
        )
    np.testing.assert_array_equal(
        arrays["group_retired_fp32"],
        assemble_tiles(expected, 1) + bias[None, :, None, None],
    )


def test_physical_fp32_prefixes_can_differ_even_with_exact_int8_dot_outputs():
    source = np.full((1, 256, 4, 4), 125, np.int8)
    source[:, 0] = 1
    weights = np.empty((1, 256, 3, 3), np.int8)
    taps = weights.reshape(1, 256, 9)
    taps[:, :, :5] = 125
    taps[:, :, 5] = 0
    taps[:, 0, 5] = 1
    taps[:, :, 6:] = -125
    exact, _ = direct_outputs(source, weights)
    np.testing.assert_array_equal(exact, dense_integer_control(source, weights))
    partial = np.zeros_like(exact, dtype=np.float32)
    for term, _ in direct_partials(source, weights):
        partial += term.astype(np.float32)
    assert np.all(exact == 7969001) and np.all(partial == 7969000)
    assert not np.array_equal(exact.astype(np.float32), partial)


def test_relative_errors_keep_zero_reference_and_no_unit_range_psnr():
    metric, per_region = error_record(
        np.ones((2, 3, 4, 4), np.float32), np.zeros((2, 3, 4, 4))
    )
    assert metric["relative_l2"] is None and metric["sum_squared_error"] == 96
    np.testing.assert_array_equal(per_region, [48, 48])
