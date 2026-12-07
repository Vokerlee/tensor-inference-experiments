from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_shared_normalization import direct_source
from normalized_control_source import POLICIES
from post_control_batch_receiver import (
    DEFAULT_MODES,
    encode_source,
    prepare_control,
    replay,
)
from producer_batch_receiver import prepare
from raw_winograd_frontends import transform
from winograd_column_scatter import ColumnScatter, assemble_tiles


def direct_queries(source, degree_limit):
    maximum = np.max(np.abs(source.astype(np.float64)), axis=-1)
    ideal = np.where(maximum > 0, maximum / 127, 1)
    scales = ideal.astype(np.float32)
    scales = np.where(
        scales.astype(np.float64) < ideal,
        np.nextafter(scales, np.float32(np.inf)),
        scales,
    )
    reciprocal = np.nextafter(np.float32(1) / scales, np.float32(0))
    coarse, fine, _ = direct_source(source, scales, reciprocal)
    degree = np.count_nonzero((fine + 128) // 256, axis=-1)
    chosen = (degree > 0) & (degree <= degree_limit)
    return (
        np.where(chosen[..., None], fine, coarse).astype(np.int32),
        np.where(chosen, scales / np.float32(2), scales).astype(np.float32),
    )


def direct_output(patches, prepared, mode):
    source = transform(patches, "fp32-direct").values
    result = np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
    for panel in range(0, prepared.outputs, 128):
        width = min(128, prepared.outputs - panel)
        collector = ColumnScatter(
            groups=(prepared.channels + 255) // 256,
            windows=source.shape[1],
            outputs=width,
        )
        for group, first in enumerate(range(0, prepared.channels, 256)):
            codes, scales = direct_queries(
                source[:, :, first : first + 256], POLICIES[mode]
            )
            partial = []
            for plane in range(16):
                bank = prepared.banks[panel, first, plane]
                integer = (
                    codes[plane].astype(np.float64) @ bank.codes.T.astype(np.float64)
                ).astype(np.int32)
                partial.append(
                    integer.astype(np.float32)
                    * scales[plane, :, None]
                    * bank.steps[None]
                )
            partial = np.stack(partial)
            for column in range(4):
                collector.push(group, column, partial[np.arange(4) * 4 + column])
        value = assemble_tiles(collector.finish())
        if prepared.bias is not None:
            value += prepared.bias[None, panel : panel + width, None, None]
        result[:, panel : panel + width] = value
    return result


@pytest.mark.parametrize("mode", POLICIES)
@pytest.mark.parametrize("channels,outputs", ((32, 129), (256, 256), (512, 128)))
def test_actual_receiver_matches_independent_two_fp_queries_and_dense_integer_dots(
    mode, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels + outputs)
    patches = (
        torch.from_numpy(rng.normal(size=(2, channels, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    weights = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    base = prepare(weights, rng.normal(size=outputs).astype(np.float32))
    control = prepare_control(base, mode=mode)
    actual = replay(patches, control, mode=mode, record_rows=True)
    expected = direct_output(patches, base, mode)
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected.view(np.uint32)
    )
    # Independent batches cannot change a row's normalization or receiving result.
    chunked = np.concatenate(
        [replay(patches[i : i + 1], control, mode=mode).output for i in range(2)]
    )
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), chunked.view(np.uint32)
    )
    q, rows = 16 * 8 * channels, 16 * 8 * ((channels + 255) // 256)
    for key in (
        "current_range_values",
        "actual_encoding_values",
        "fp32_normalization_products",
        "normalized_fp32_bit_decoded_values",
    ):
        assert actual.work[key] == q
    assert actual.work["integer_query_values"] == 2 * q
    assert actual.work["reciprocal_values"] == actual.work["source_rows"] == rows
    assert actual.work["actual_carrier_container_bytes"] == 2 * q
    assert actual.work["reference_candidate_code_bytes"] == 8 * q
    assert actual.work["reference_normalized_array_bytes"] == 4 * q
    assert actual.work["source_header_logical_bytes"] == rows * (
        4 if mode == "normalized8" else 5
    )
    assert actual.work["source_header_reference_bytes"] == 5 * rows
    assert actual.work["source_sparse_count_and_entry_bytes"] == 2 * sum(
        int(r["selected_degree"].sum()) for r in actual.source_rows
    )
    assert (
        actual.work["peak_prepared_weight_sum_bytes"]
        == actual.work["high_vectors"]
        == 0
    )


@pytest.mark.parametrize("mode", POLICIES)
def test_zero_rows_keep_normal_scales_and_no_correction(mode):
    result, stats, rows = encode_source(
        np.zeros((16, 2, 256), np.float32), mode=mode, record_rows=True
    )
    assert np.all(result.codes == 0) and np.all(result.steps == 1)
    assert not np.any(rows["selected_degree"]) and not np.any(rows["live"])
    assert stats["source_sparse_count_and_entry_bytes"] == 0


def test_optional_normalized_modes_do_not_expand_default_campaign():
    assert DEFAULT_MODES == ("zero-point8", "adaptive9-s8")
