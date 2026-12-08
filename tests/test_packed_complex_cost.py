"""A packed36-value state still pays46 raw products and typed codec work."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_packed_complex_state import case_inventory


def sample(format):
    # One row/output, two K blocks:36state values but46products per block.
    width = 4 if format == "fp32" else 2
    return dict(
        case=format,
        coordinate_state_format=format,
        vs_native={},
        tails={},
        calls=[
            dict(
                work=dict(
                    coordinate_state_read_bytes=108 * width,
                    coordinate_state_write_bytes=72 * width,
                    coordinate_state_initialization_bytes=36 * width,
                    coordinate_state_to_fp32_values=108 * int(format != "fp32"),
                    coordinate_fp32_to_state_values=72 * int(format != "fp32"),
                    fixed_fp32_return_bytes=92 * 512,
                    scalar_scale_multiplies=144,
                    issued_vectors=92,
                    peak_internal_result_workspace_bytes=308
                    if format == "fp32"
                    else 236,
                )
            )
        ],
    )


def test_packing_cannot_remove_native_products_or_late_codec_passes():
    full, half = [case_inventory(sample(format)) for format in ("fp32", "fp16")]
    assert full["issued_vectors"] == half["issued_vectors"] == 92
    assert full["fixed_fp32_return_bytes"] == half["fixed_fp32_return_bytes"] == 47104
    assert full["inline_state_codec_bytes"] == 864
    assert half["inline_state_codec_bytes"] == 432
    assert half["scalar_state_additions"] == full["scalar_state_additions"] == 72
    assert (
        half["coordinate_state_to_fp32_values"]
        + half["coordinate_fp32_to_state_values"]
        == 180
    )
    assert half["raw_sram_staged_bytes"] < full["raw_sram_staged_bytes"]
    assert half["post_fp32_store_codec_bytes"] > full["post_fp32_store_codec_bytes"]


def test_unsupported_format_cannot_borrow_a_two_byte_inventory():
    with pytest.raises(ValueError):
        case_inventory(sample("int8"))
