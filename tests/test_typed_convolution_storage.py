"""Byte inventories against actual arrays and exhaustive capacity admission."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convolution_residency import Contract, footprint as legacy
from coordinate_state import CoordinateState
from coordinate_column_inverse import inverse as real_inverse
from packed_complex_inverse import inverse as complex_inverse
from quadratic_winograd import scheme
from typed_convolution_storage import (
    ResultLayout,
    ServiceStorage,
    footprint,
    maximum_cohort,
)


LAYOUTS = tuple(
    ResultLayout(method, fmt)
    for method in ("complex46", "quadratic49")
    for fmt in ("fp32", "fp16", "bf16")
) + (ResultLayout("f2-local", "fp32"),)


@pytest.mark.parametrize("layout", LAYOUTS[:6])
def test_coordinate_inventory_matches_actual_owned_inverse_arrays(layout):
    r, n = 3, 7
    planes = 36 if layout.input_geometry == "complex46" else 49
    state = CoordinateState(planes, r, n, layout.format)
    if planes == 36:
        _, actual = complex_inverse(state)
    else:
        _, actual = real_inverse(state, scheme("quadratic-f4").output.numpy())
    result = footprint(layout, 257, n, r, 2, Contract(1 << 20, 1 << 20))["result"]
    assert result["coordinate_owned_bytes"] == state.owned_bytes
    assert (
        result["coordinate_owned_bytes"] + result["inverse_workspace_bytes"]
        == actual["peak_internal_result_workspace_bytes"]
    )
    assert result["output_copy_bytes"] == np.empty((r, n, 4, 4), np.float32).nbytes
    assert (
        result["raw_prefix_bytes"]
        == np.empty((2 if planes == 36 else 1, r, 128), np.float32).nbytes
    )
    assert (
        result["fixed_return_queue_bytes"]
        == result["inflight_state_register_reservation_bytes"]
        == 4096
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("padded", [False, True])
def test_maximal_cohort_matches_independently_enumerated_admission(layout, padded):
    contract = Contract(700000, 900000, padded_source=padded)
    chosen = maximum_cohort(layout, 257, 129, 128, 4, contract)
    fitting = []
    for r in range(1, 129):
        memory = footprint(layout, 257, 129, r, 4, contract)
        assert memory["result_peak_bytes"] == sum(memory["result"].values())
        if (
            memory["argument_peak_bytes"] <= contract.argument_bytes
            and memory["result_peak_bytes"] <= contract.result_bytes
        ):
            fitting.append(r)
    assert chosen == max(fitting, default=0)
    assert fitting == list(range(1, chosen + 1))


def test_result_precision_cannot_shrink_input_codes_or_fixed_prefix_ports():
    args = (257, 7, 3, 1, Contract(1 << 20, 1 << 20))
    wide = footprint(ResultLayout("complex46", "fp32"), *args)
    half = footprint(ResultLayout("complex46", "fp16"), *args)
    assert wide["argument"] == half["argument"]
    assert (
        wide["result"]["raw_prefix_bytes"] == half["result"]["raw_prefix_bytes"] == 3072
    )
    assert wide["result_peak_bytes"] - half["result_peak_bytes"] == 36 * 3 * 7 * 2
    assert half["result"]["state_version_reservation_bytes"] == 896
    assert half["result"]["prefix_tag_reservation_bytes"] == 64


def test_local_f2_preserves_existing_role_state_and_metadata():
    contract = Contract(1 << 20, 1 << 20)
    original = legacy("f2-local", 257, 129, 3, 1, contract)
    typed = footprint(ResultLayout("f2-local", "fp32"), 257, 129, 3, 1, contract)
    assert all(
        typed["result"][key] == value for key, value in original["result"].items()
    )
    assert typed["argument"] == original["argument"]
    with pytest.raises(ValueError):
        ResultLayout("f2-local", "fp16")


def test_missing_service_storage_or_unsupported_format_is_not_a_free_capacity_win():
    layout = ResultLayout("complex46", "fp16")
    assert maximum_cohort(layout, 128, 128, 3, 1, Contract(1, 1)) == 0
    with pytest.raises(ValueError):
        footprint(layout, 128, 128, 3, 1, Contract(1 << 20, 1 << 20, queue_vectors=0))
    with pytest.raises(ValueError):
        ServiceStorage(version_tag_bytes_per_vector=0)
    with pytest.raises(ValueError):
        ResultLayout("complex46", "int8")
