"""Independent whole-region layouts reject integer, scale and retirement damage."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from audit_spatial_digit_quality import audit_arrays
from probe_spatial_affine_winograd import quantize
from probe_spatial_digit_quality import execute_operator
from probe_spatial_winograd_digits import screen_group
from spatial_current_work_audit import current_work
from spatial_digit_execution import evaluate, prepare
from probe_spatial_affine_winograd import windows
from probe_spatial_digit_quality import aggregate_cost


def fixture():
    rng = np.random.default_rng(413)
    patches = rng.normal(size=(2, 32, 6, 6)).astype(np.float32)
    weights = rng.normal(size=(5, 32, 3, 3)).astype(np.float32)
    bias = np.arange(5, dtype=np.float32)
    sc, se = quantize(patches, (1, 2, 3), 8)
    wc, we = quantize(weights, (1, 2, 3), 8)
    rows, _ = screen_group(sc, wc)
    for row in rows:
        row.update(
            group=0,
            source_code_identity=array_identity(sc),
            weight_code_identity=array_identity(wc),
            source_exponent_identity=array_identity(se),
            weight_exponent_identity=array_identity(we),
        )
    _, arrays = execute_operator(patches, weights, bias, rows, ["none", "dc", "planes"])
    return patches, weights, bias, arrays


def test_independent_full_region_integer_and_retirement_replay():
    patches, weights, bias, arrays = fixture()
    result = audit_arrays(patches, weights, bias, arrays)
    assert result["integer_group_values_checked"] == 2 * 4 * 5 * 4
    assert result["retired_values_checked"] == 2 * 2 * 5 * 16


@pytest.mark.parametrize(
    "name",
    [
        "integer_group_outputs",
        "source_exponents",
        "weight_exponents",
        "group_retired_fp32",
        "direct_partial_fp32",
    ],
)
def test_each_preserved_contract_rejects_altered_values(name):
    patches, weights, bias, arrays = fixture()
    arrays[name].flat[0] += 1
    with pytest.raises(AssertionError):
        audit_arrays(patches, weights, bias, arrays)


@pytest.mark.parametrize(
    "source_encoding,weight_encoding",
    [("pot", "linear"), ("linear", "pot"), ("linear", "linear")],
)
def test_independent_changed_encoding_scale_and_fresh_work_replay(
    source_encoding, weight_encoding
):
    rng = np.random.default_rng(413)
    patches = rng.normal(size=(1, 384, 6, 6)).astype(np.float32)
    weights = (rng.normal(size=(131, 384, 3, 3)) * 0.03125).astype(np.float32)
    bias = np.arange(131, dtype=np.float32)
    execution, arrays = execute_operator(
        patches,
        weights,
        bias,
        [],
        ["none"],
        source_encoding=source_encoding,
        weight_encoding=weight_encoding,
    )
    result = audit_arrays(
        patches,
        weights,
        bias,
        arrays,
        source_encoding=source_encoding,
        weight_encoding=weight_encoding,
        execution=execution,
    )
    assert result["integer_group_values_checked"] == 2 * 4 * 131 * 4
    execution[0]["issued_vectors"] += 1
    with pytest.raises(AssertionError):
        audit_arrays(
            patches,
            weights,
            bias,
            arrays,
            source_encoding=source_encoding,
            weight_encoding=weight_encoding,
            execution=execution,
        )


def test_changed_linear_step_is_rejected_before_output_metrics():
    patches, weights, bias, _ = fixture()
    execution, arrays = execute_operator(
        patches,
        weights,
        bias,
        [],
        ["none"],
        source_encoding="linear",
        weight_encoding="linear",
    )
    arrays["source_steps"][0, 0] *= 2
    with pytest.raises(AssertionError):
        audit_arrays(
            patches,
            weights,
            bias,
            arrays,
            source_encoding="linear",
            weight_encoding="linear",
            execution=execution,
        )


@pytest.mark.parametrize("mode", ["none", "dc", "planes"])
def test_fresh_work_replay_includes_partial_output_panel_and_source_corrections(mode):
    rng = np.random.default_rng(413)
    source = rng.integers(-127, 128, (2, 128, 6, 6), dtype=np.int16).astype(np.int8)
    source[0] = 100
    weights = rng.integers(-127, 128, (131, 128, 3, 3), dtype=np.int16).astype(np.int8)
    measured = []
    for first in range(0, len(weights), 128):
        prepared = prepare(weights[first : first + 128])
        _, cost = evaluate(windows(source), prepared, source_mode=mode)
        cost.update(
            prepared_weight_digit_bank_bytes=int(prepared.presence.sum()) * 256 * 128,
            direct_weight_live_code_bytes=weights[first : first + 128].size,
        )
        measured.append(cost)
    assert current_work(source, weights, mode) == aggregate_cost(measured)
