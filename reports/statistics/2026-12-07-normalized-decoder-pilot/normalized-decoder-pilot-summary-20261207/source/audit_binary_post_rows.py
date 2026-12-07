"""Independent saved binary decisions, selected scales and work accounting.

No source encoder, precision selector or receiving executor is imported.
Compact rows establish decision/ledger consistency, not source-code recovery
from hashes or physical source-buffer traffic.
"""

from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from post_control_geometry import geometry


POLICIES = ("binary8", "binary9-s4", "binary9-s4-z0")
FIELDS = (
    ("selected_degree", np.uint8),
    ("candidate_degree", np.uint16),
    ("live", np.uint8),
    ("fine", np.uint8),
    ("candidate_live", np.uint8),
    ("coarse_live", np.uint8),
    ("base_exponent", np.int16),
    ("selected_exponent", np.int16),
)
FRONTEND_KEYS = (
    "fp32_bit_decoded_values",
    "integer_query_values",
    "actual_carrier_container_bytes",
    "proposed_packed_carrier_bytes",
    "proposed_exponent_bytes",
)


def check_layer(layer, mode, batch_size):
    layout = geometry(layer)
    assert mode in POLICIES and layer["source_mode"] == mode
    rows = 16 * layout.windows * layout.groups
    work = layer["work"]
    assert work["merged_coordinate_vectors"] == rows * layout.panels
    assert (
        work["high_vectors"]
        == work["paired_merge_scalar_additions"]
        == work["actual_two_product_rows"]
        == 0
    )
    assert (
        work["issued_vectors"] == work["low_vectors"] == work["actual_one_product_rows"]
    )
    assert work["zero_coordinate_rows"] == work["actual_zero_product_rows"]
    assert (
        work["actual_zero_product_rows"] + work["issued_vectors"]
        == rows * layout.panels
    )
    assert work["zero_weight_coordinate_rows"] == 0
    assert (
        work["peak_prepared_weight_sum_bytes"]
        == work["peak_prepared_weight_sum_padded_bytes"]
        == 0
    )
    assert [
        tuple(p) for batch in layer["source_batches"] for p in batch["locations_yx"]
    ] == [(y, x) for y in range(0, layout.height, 4) for x in range(0, layout.width, 4)]
    refined = entries = fine = zero_fine = 0
    frontend = {key: 0 for key in FRONTEND_KEYS}
    for batch in layer["source_batches"]:
        count = len(batch["locations_yx"])
        assert 1 <= count <= batch_size and batch["source_placement"] == "consumer"
        assert batch["raw_patch_identity"]["shape"] == [count, layout.channels, 6, 6]
        assert [stripe["channel_start"] for stripe in batch["stripes"]] == layout.starts
        for stripe in batch["stripes"]:
            assert stripe["channels"] == 256 and stripe["mode"] == mode
            count_rows = 16 * 4 * count
            values = 256 * count_rows
            for name, dtype, shape in (
                ("codes", np.int32, [16, 4 * count, 256]),
                ("steps", np.float32, [16, 4 * count]),
                ("precision", np.uint8, [16, 4 * count]),
                ("selected_exponents", np.int16, [16, 4 * count]),
            ):
                assert (
                    stripe[name]["dtype"] == np.dtype(dtype).str
                    and stripe[name]["shape"] == shape
                )
            assert (
                stripe["current_range_values"]
                == stripe["actual_encoding_values"]
                == values
            )
            header = count_rows * (1 if mode == "binary8" else 2)
            assert stripe["source_header_logical_bytes"] == header
            assert stripe["source_header_reference_bytes"] == count_rows * 5
            front = stripe["frontend"]
            expected = dict(
                fp32_bit_decoded_values=values,
                integer_query_values=2 * values,
                actual_carrier_container_bytes=2 * values,
                proposed_packed_carrier_bytes=352 * count_rows,
                proposed_exponent_bytes=count_rows,
            )
            assert (
                front["observed_source_values"] == values
                and front["source_rows"] == count_rows
            )
            assert front["scale_domain"] == [-125, 120]
            for key, value in expected.items():
                assert front[key] == value
                frontend[key] += value
            choice = stripe["selection"]
            assert (
                choice["source_policy"] == mode and choice["total_rows"] == count_rows
            )
            assert choice["threshold"] == (0 if mode == "binary8" else 4)
            assert 0 <= choice["refined_rows"] <= choice["fine_rows"] <= count_rows
            assert (
                choice["zero_high_fine_rows"]
                == choice["fine_rows"] - choice["refined_rows"]
            )
            assert (
                choice["refined_rows"]
                <= choice["sparse_high_entries"]
                <= 4 * choice["refined_rows"]
            )
            if mode != "binary9-s4-z0":
                assert choice["zero_high_fine_rows"] == 0
            if mode == "binary8":
                assert choice["fine_rows"] == choice["sparse_high_entries"] == 0
            assert choice["source_header_logical_bytes"] == header
            assert (
                stripe["source_sparse_count_and_entry_bytes"]
                == choice["source_sparse_count_and_entry_bytes"]
                == 2 * choice["sparse_high_entries"]
            )
            fine += choice["fine_rows"]
            refined += choice["refined_rows"]
            entries += choice["sparse_high_entries"]
            zero_fine += choice["zero_high_fine_rows"]
    assert work["current_range_values"] == work["actual_encoding_values"] == rows * 256
    assert work["source_header_logical_bytes"] == rows * (1 if mode == "binary8" else 2)
    assert work["source_header_reference_bytes"] == rows * 5
    assert work["source_sparse_count_and_entry_bytes"] == 2 * entries
    assert work["sparse_correction_vectors"] == refined * layout.panels
    assert work["padded_vector_correction_steps"] == entries * layout.panels
    assert work["rhs_row_read_bytes"] == 128 * entries * layout.panels
    for key, value in frontend.items():
        assert work[key] == value
    assert work["source_fine_rows"] == fine
    assert work["source_refined_rows"] == refined
    assert work["source_zero_high_fine_rows"] == zero_fine
    return rows * layout.panels


def check_trace(path, case):
    mode, trace = case["mode"], case["row_trace"]
    attachment = Path(path).parent / trace["arrays"]
    assert digest(attachment) == trace["arrays_sha256"]
    assert [item["layer"] for item in trace["layers"]] == [
        layer["layer"] for layer in case["layers"]
    ]
    checked, keys = 0, set()
    with np.load(attachment, allow_pickle=False) as arrays:
        for indexed, layer in zip(trace["layers"], case["layers"], strict=True):
            layout = geometry(layer)
            assert [batch["locations_yx"] for batch in indexed["batches"]] == [
                batch["locations_yx"] for batch in layer["source_batches"]
            ]
            assert [
                group["channel_start"] for group in indexed["groups"]
            ] == layout.starts
            total_windows = sum(batch["windows"] for batch in indexed["batches"])
            live = entries = 0
            for group_index, group in enumerate(indexed["groups"]):
                assert set(group["arrays"]) == {name for name, _ in FIELDS}
                values = {}
                for field, dtype in FIELDS:
                    meta = group["arrays"][field]
                    assert meta["key"] not in keys
                    keys.add(meta["key"])
                    value = arrays[meta["key"]]
                    assert value.dtype == dtype and value.shape == (16, total_windows)
                    assert array_identity(value) == meta["identity"]
                    values[field] = value
                candidate = values["candidate_degree"]
                assert np.all(candidate <= 256)
                for field in ("live", "fine", "candidate_live", "coarse_live"):
                    assert np.all(values[field] <= 1)
                assert np.all((candidate > 0) <= values["candidate_live"])
                assert np.all(values["coarse_live"] <= values["candidate_live"])
                if mode == "binary8":
                    fine = np.zeros(candidate.shape, bool)
                elif mode == "binary9-s4":
                    fine = (candidate > 0) & (candidate <= 4)
                    np.testing.assert_array_equal(
                        values["candidate_live"], values["coarse_live"]
                    )
                else:
                    assert mode == "binary9-s4-z0"
                    fine = (candidate <= 4) & (values["candidate_live"] > 0)
                np.testing.assert_array_equal(values["fine"], fine)
                np.testing.assert_array_equal(
                    values["selected_degree"], np.where(fine, candidate, 0)
                )
                np.testing.assert_array_equal(
                    values["live"],
                    np.where(fine, values["candidate_live"], values["coarse_live"]),
                )
                assert np.all(
                    (values["base_exponent"] >= -125) & (values["base_exponent"] <= 120)
                )
                np.testing.assert_array_equal(
                    values["selected_exponent"],
                    values["base_exponent"] + (~fine).astype(np.int16),
                )
                start = 0
                for batch, source in zip(
                    indexed["batches"], layer["source_batches"], strict=True
                ):
                    assert batch["windows"] == 4 * len(batch["locations_yx"])
                    end = start + batch["windows"]
                    stripe = source["stripes"][group_index]
                    for field, value in values.items():
                        assert (
                            array_identity(value[:, start:end])
                            == stripe["row_identities"][field]
                        )
                    f = fine[:, start:end]
                    s = values["selected_degree"][:, start:end]
                    choice = stripe["selection"]
                    assert choice["fine_rows"] == int(f.sum())
                    assert choice["zero_high_fine_rows"] == int(np.sum(f & (s == 0)))
                    assert choice["refined_rows"] == int(np.count_nonzero(s))
                    assert choice["sparse_high_entries"] == int(s.sum())
                    assert (
                        array_identity(np.where(f, 9, 8).astype(np.uint8))
                        == stripe["precision"]
                    )
                    exponent = values["selected_exponent"][:, start:end]
                    assert array_identity(exponent) == stripe["selected_exponents"]
                    assert (
                        array_identity(
                            np.ldexp(np.ones(exponent.shape, np.float32), exponent)
                        )
                        == stripe["steps"]
                    )
                    assert (
                        np.bincount(s.ravel(), minlength=9).tolist()
                        == stripe["selected_degree_histogram"]
                    )
                    assert (
                        np.bincount(
                            candidate[:, start:end].ravel(), minlength=257
                        ).tolist()
                        == stripe["candidate_degree_histogram"]
                    )
                    start = end
                assert start == total_windows
                live += int(values["live"].sum())
                entries += int(values["selected_degree"].sum())
                checked += candidate.size
            assert live * layout.panels == layer["work"]["issued_vectors"]
            assert (
                entries * layout.panels
                == layer["work"]["padded_vector_correction_steps"]
            )
        assert keys == set(arrays.files)
    return checked


def check_case(path, case, batch_size):
    assert case["mode"] in POLICIES
    rows = sum(check_layer(layer, case["mode"], batch_size) for layer in case["layers"])
    return dict(
        logical_rows_checked=rows, source_trace_rows_checked=check_trace(path, case)
    )
