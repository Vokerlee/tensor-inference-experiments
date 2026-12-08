from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from axis_prefix_layout import widths_from_geometry, layout


def test_negative_norm_is_rejected_before_width_planning():
    with pytest.raises(ValueError):
        layout(np.full((4, 1), -1, np.int32), np.ones(1, bool))


def test_symmetric_domain_is_essential_for_24bit_second_prefix():
    assert widths_from_geometry(256)["stored_a_bits"] == 25
    assert widths_from_geometry(256)["stored_b_bits"] == 24
    assert widths_from_geometry(256, 128)["stored_b_bits"] == 25
    assert widths_from_geometry(256)["native_fp32_vertical_exact"]


def test_worst_case_byte_plan_is_bounded_before_products():
    l1 = np.full((4, 2), 256 * 127, np.int32)
    on = layout(l1, np.ones(2, bool))
    off = layout(l1, np.zeros(2, bool))
    assert on["typed_vertical_bytes"] == 2 * (512 + 384)
    assert (
        off["typed_vertical_bytes"] == off["zero_gated_fp32_vertical_bytes"] == 2 * 1024
    )
    assert on["strict_fp32_return_extra_conversion_vectors"] == 12
    assert on["typed_return_saved_conversion_vectors"] == 4
    assert on["vertical_reads"] == on["vertical_writes"] == 10


def test_dead_and_zero_sources_do_not_receive_fake_compression_credit():
    l1 = np.zeros((4, 1), np.int32)
    l1[3] = 127
    result = layout(l1, np.ones(1, bool))
    assert (
        result["typed_vertical_bytes"] == result["zero_gated_fp32_vertical_bytes"] == 0
    )
    assert result["vertical_reads"] == result["vertical_writes"] == 0


def test_offsets_are_stream_prefixes_with_no_post_product_allocation():
    values = np.array(
        [[100, 30000, 0], [200, 0, 500], [300, 100, 0], [400, 400, 0]], np.int32
    )
    result = layout(values, np.array([True, False, True]))
    offsets = [0, 0]
    for slot in result["slots"]:
        assert [slot["a_word_offset"], slot["b_word_offset"]] == offsets
        offsets[0] += slot["a_words"]
        offsets[1] += slot["b_words"]
    assert 4 * sum(offsets) == result["typed_vertical_bytes"]
