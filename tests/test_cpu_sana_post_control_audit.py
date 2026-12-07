from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cpu_sana_post_controls import check_layer


def layer(mode):
    work = dict(
        merged_coordinate_vectors=512,
        issued_vectors=512,
        low_vectors=512,
        high_vectors=0,
        actual_two_product_rows=0,
        actual_one_product_rows=512,
        actual_zero_product_rows=0,
        paired_merge_scalar_additions=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
    )
    stripes = []
    if mode != "raw-post8":
        affine = mode == "zero-point8"
        for start in (0, 256):
            stripe = dict(
                channel_start=start,
                channels=256,
                mode=mode,
                codes=dict(shape=[16, 4, 256]),
                steps=dict(shape=[16, 4]),
                current_range_values=16384,
                actual_encoding_values=16384 * (1 if affine else 2),
                source_header_logical_bytes=64 * (5 if affine else 4),
                source_header_reference_bytes=64 * (6 if affine else 4),
            )
            if affine:
                stripe["centers"] = dict(dtype="<i2", shape=[16, 4])
            else:
                stripe.update(
                    precision=dict(dtype="|u1", shape=[16, 4]),
                    source_sparse_count_and_entry_bytes=10,
                    selection=dict(
                        threshold=8,
                        total_rows=64,
                        refined_rows=2,
                        sparse_high_entries=3,
                        offline_encoding_values=32768,
                        proposed_lazy_fine_encoding_values=16384,
                        proposed_lazy_fallback_encoding_values=62 * 256,
                    ),
                )
            stripes.append(stripe)
        work.update(
            actual_encoding_values=32768 * (1 if affine else 2),
            current_range_values=32768,
            source_header_logical_bytes=128 * (5 if affine else 4),
        )
        if affine:
            work.update(
                correction_vectors=512,
                padded_correction_components=65536,
                uncached_weight_sum_read_bytes=131072,
                once_per_context_weight_sum_read_bytes=32768,
                peak_prepared_weight_sum_bytes=32768,
                peak_prepared_weight_sum_padded_bytes=32768,
            )
        else:
            work.update(
                peak_prepared_weight_sum_bytes=0,
                peak_prepared_weight_sum_padded_bytes=0,
                sparse_correction_vectors=16,
                padded_vector_correction_steps=24,
                rhs_row_read_bytes=3072,
                source_sparse_count_and_entry_bytes=20,
            )
    return dict(
        input_shape=[1, 512, 4, 4],
        output_shape=[1, 512, 4, 4],
        source_mode=mode,
        work=work,
        source_batches=[
            dict(
                locations_yx=[[0, 0]],
                source_placement="consumer",
                raw_patch_identity=dict(shape=[1, 512, 6, 6]),
                stripes=stripes,
            )
        ],
    )


@pytest.mark.parametrize("mode", ("raw-post8", "zero-point8", "adaptive9-s8"))
def test_complete_layer_work_has_explicit_source_and_correction_coverage(mode):
    assert check_layer(layer(mode), mode, 16) == 512


@pytest.mark.parametrize(
    "mode,key",
    (
        ("zero-point8", "uncached_weight_sum_read_bytes"),
        ("zero-point8", "peak_prepared_weight_sum_bytes"),
        ("adaptive9-s8", "rhs_row_read_bytes"),
        ("adaptive9-s8", "actual_encoding_values"),
    ),
)
def test_free_corrections_weight_state_or_second_encoding_are_rejected(mode, key):
    bad = deepcopy(layer(mode))
    bad["work"][key] = 0
    with pytest.raises(AssertionError):
        check_layer(bad, mode, 16)


def test_missing_source_group_is_rejected():
    bad = layer("adaptive9-s8")
    bad["source_batches"][0]["stripes"].pop()
    with pytest.raises(AssertionError):
        check_layer(bad, "adaptive9-s8", 16)


def recorded_case(tmp_path):
    import numpy as np
    from post_control_batch_receiver import encode_source
    from post_control_rows import Recorder

    values = np.ones((16, 4, 256), np.float32)
    values[:, ::2, 0] = 100
    groups, stripes = [], []
    for first in (0, 256):
        _, statistics, rows = encode_source(
            values, mode="adaptive9-s2", record_rows=True
        )
        groups.append(dict(channel_start=first, **rows))
        stripes.append(statistics)
    recorder = Recorder()
    recorder.add("conv", [(0, 0)], groups)
    trace = recorder.save(tmp_path / "rows.npz", ["conv"])
    return dict(
        mode="adaptive9-s2",
        row_trace=trace,
        layers=[
            dict(
                layer="conv",
                input_shape=[1, 512, 4, 4],
                output_shape=[1, 512, 4, 4],
                source_batches=[dict(locations_yx=[[0, 0]], stripes=stripes)],
                work=dict(
                    issued_vectors=4 * sum(int(g["live"].sum()) for g in groups),
                    padded_vector_correction_steps=4
                    * sum(int(g["selected_degree"].sum()) for g in groups),
                ),
            )
        ],
    )


def test_saved_row_audit_replays_current_degree_rule_and_binds_batches(tmp_path):
    from audit_cpu_sana_post_controls import check_row_trace

    assert check_row_trace(tmp_path / "report.json", recorded_case(tmp_path)) == 128


def test_saved_row_audit_rejects_relabelled_batch_locations(tmp_path):
    from audit_cpu_sana_post_controls import check_row_trace

    case = recorded_case(tmp_path)
    case["row_trace"]["layers"][0]["batches"][0]["locations_yx"] = [[4, 0]]
    with pytest.raises(AssertionError):
        check_row_trace(tmp_path / "report.json", case)
