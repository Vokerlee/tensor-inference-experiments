"""Independent saved gain/degree decisions and mixed correction accounting.

No selector, source encoder, Torch or receiving-product executor is imported.
Saved scale observations and static W-sum activity masks are bound and replayed;
this is not an independent neural forward or weight-sum computation.
"""

import numpy as np

from array_evidence_audit import array_identity, digest
from post_control_geometry import geometry

POLICIES = {
    "range-carry-s4-g1": (4, 1.0),
    "range-carry-s8-g1": (8, 1.0),
    "range-carry-s8-g1.5": (8, 1.5),
}
FIELDS = (
    ("selected_degree", np.uint8),
    ("candidate_degree", np.uint16),
    ("live", np.uint8),
    ("coarse_step", np.float32),
    ("fine_step", np.float32),
    ("coarse_center", np.int16),
    ("selected_center", np.int16),
)


def decision(rows, *, threshold, gain):
    d = rows["candidate_degree"]
    coarse = rows["coarse_step"]
    fine = rows["fine_step"]
    assert np.all(d <= 256) and np.all(rows["live"] <= 1)
    assert (
        np.isfinite(coarse).all()
        and np.isfinite(fine).all()
        and np.all(coarse > 0)
        and np.all(fine > 0)
    )
    assert np.all((rows["coarse_center"] >= -127) & (rows["coarse_center"] <= 128))
    active = d > 0
    gate = active & (coarse >= np.multiply(fine, np.float32(gain), dtype=np.float32))
    chosen = gate & (d <= threshold)
    np.testing.assert_array_equal(rows["live"], active.astype(np.uint8))
    np.testing.assert_array_equal(
        rows["selected_degree"], np.where(chosen, d, 0).astype(np.uint8)
    )
    np.testing.assert_array_equal(
        rows["selected_center"],
        np.where(chosen, 0, rows["coarse_center"]).astype(np.int16),
    )
    return active, gate, chosen, np.where(chosen, fine, coarse).astype(np.float32)


def check_case(path, case, batch_size):
    threshold, gain = POLICIES[case["mode"]]
    trace = case["row_trace"]
    ap = path.parent / trace["arrays"]
    assert digest(ap) == trace["arrays_sha256"]
    assert [r["layer"] for r in trace["layers"]] == [r["layer"] for r in case["layers"]]
    checked = logical = 0
    keys = set()
    with np.load(ap, allow_pickle=False) as arrays:
        for indexed, layer in zip(trace["layers"], case["layers"], strict=True):
            layout = geometry(layer)
            c, h, w = layout.channels, layout.height, layout.width
            assert layer["source_mode"] == case["mode"]
            contexts = layout.contexts
            logical += contexts
            work = layer["work"]
            assert (
                work["high_vectors"]
                == work["paired_merge_scalar_additions"]
                == work["actual_two_product_rows"]
                == 0
            )
            assert work["merged_coordinate_vectors"] == contexts
            assert (
                work["issued_vectors"]
                == work["low_vectors"]
                == work["actual_one_product_rows"]
            )
            assert (
                work["actual_zero_product_rows"] + work["actual_one_product_rows"]
                == contexts
            )
            assert (
                work["zero_weight_coordinate_rows"] == 0
                and work["zero_coordinate_rows"] == work["actual_zero_product_rows"]
            )
            expected_locations = [
                [y, x] for y in range(0, h, 4) for x in range(0, w, 4)
            ]
            assert [
                p for batch in indexed["batches"] for p in batch["locations_yx"]
            ] == expected_locations
            assert [x["locations_yx"] for x in indexed["batches"]] == [
                x["locations_yx"] for x in layer["source_batches"]
            ]
            assert [g["channel_start"] for g in indexed["groups"]] == layout.starts
            total_windows = sum(b["windows"] for b in indexed["batches"])
            live_count = entries = refined_count = offsets = once_reads = (
                source_rows
            ) = 0
            for group_index, g in enumerate(indexed["groups"]):
                rows = {}
                for field, dtype in FIELDS:
                    meta = g["arrays"][field]
                    value = arrays[meta["key"]]
                    assert meta["key"] not in keys
                    keys.add(meta["key"])
                    assert (
                        array_identity(value) == meta["identity"]
                        and value.dtype == dtype
                        and value.shape == (16, total_windows)
                    )
                    rows[field] = value
                active, gate, chosen, steps = decision(
                    rows, threshold=threshold, gain=gain
                )
                start = 0
                static_mask = None
                for batch, source in zip(
                    indexed["batches"], layer["source_batches"], strict=True
                ):
                    assert 1 <= len(batch["locations_yx"]) <= batch_size and batch[
                        "windows"
                    ] == 4 * len(batch["locations_yx"])
                    end = start + batch["windows"]
                    stripe = source["stripes"][group_index]
                    assert (
                        stripe["channel_start"] == g["channel_start"]
                        and stripe["channels"] == 256
                        and stripe["mode"] == case["mode"]
                    )
                    assert source["raw_patch_identity"]["shape"] == [
                        len(batch["locations_yx"]),
                        c,
                        6,
                        6,
                    ]
                    for field, value in rows.items():
                        assert (
                            array_identity(value[:, start:end])
                            == stripe["row_identities"][field]
                        )
                    s = stripe["selection"]
                    n = 16 * batch["windows"]
                    a = active[:, start:end]
                    gate_part = gate[:, start:end]
                    ch = chosen[:, start:end]
                    degree = rows["selected_degree"][:, start:end]
                    center = rows["selected_center"][:, start:end]
                    assert array_identity(steps[:, start:end]) == stripe["steps"]
                    assert array_identity(center) == stripe["centers"]
                    assert (
                        array_identity(np.where(ch, 9, 8).astype(np.uint8))
                        == stripe["precision"]
                    )
                    expected = dict(
                        threshold=threshold,
                        gain=gain,
                        source_rows=n,
                        active_rows=int(a.sum()),
                        gain_eligible_rows=int(gate_part.sum()),
                        refined_rows=int(ch.sum()),
                        rejected_after_fine_rows=int((gate_part & ~ch).sum()),
                        sparse_high_entries=int(degree.sum()),
                        reference_encoding_values=2 * n * 256,
                        range_observation_values=n * 256,
                    )
                    for field, value in expected.items():
                        assert s[field] == value, field
                    assert s["proposed_lazy_fine_encoding_values"] == 256 * int(
                        gate_part.sum()
                    )
                    assert s["proposed_lazy_coarse_encoding_values"] == 256 * int(
                        (a & ~ch).sum()
                    )
                    assert (
                        s["proposed_lazy_total_encoding_values"]
                        == s["proposed_lazy_fine_encoding_values"]
                        + s["proposed_lazy_coarse_encoding_values"]
                    )
                    assert s["proposed_lazy_extra_encoding_values"] == 256 * int(
                        (gate_part & ~ch).sum()
                    )
                    assert s["proposed_trial_code_write_bytes"] == 256 * int(
                        gate_part.sum()
                    )
                    assert s["proposed_accepted_trial_code_read_bytes"] == 256 * int(
                        ch.sum()
                    )
                    assert (
                        s["proposed_single_row_source_trial_and_packet_bytes"]
                        == 1282 + 2 * threshold
                    )
                    assert s["logical_header_and_sparse_bytes"] == 6 * n + 2 * int(
                        degree.sum()
                    )
                    assert (
                        stripe["actual_encoding_values"] == 2 * n * 256
                        and stripe["current_range_values"] == n * 256
                    )
                    assert stripe["source_header_logical_bytes"] == 6 * n and stripe[
                        "source_sparse_count_and_entry_bytes"
                    ] == 2 * int(degree.sum())
                    mask = np.asarray(stripe["weight_sum_active_panels"])
                    assert mask.shape == (layout.panels, 16) and mask.dtype == np.bool_
                    if static_mask is None:
                        static_mask = mask
                    else:
                        np.testing.assert_array_equal(mask, static_mask)
                    for plane in range(16):
                        offset_rows = int(np.count_nonzero(center[plane]))
                        panels = int(mask[:, plane].sum())
                        offsets += panels * offset_rows
                        once_reads += 256 * panels * bool(offset_rows)
                    source_rows += n
                    start = end
                assert start == total_windows
                live_count += int(rows["live"].sum())
                entries += int(rows["selected_degree"].sum())
                refined_count += int(chosen.sum())
                checked += chosen.size
            assert work["issued_vectors"] == layout.panels * live_count
            assert (
                work["padded_vector_correction_steps"] == layout.panels * entries
                and work["rhs_row_read_bytes"] == 128 * layout.panels * entries
            )
            assert work["sparse_correction_vectors"] == layout.panels * refined_count
            assert (
                work["offset_correction_vectors"] == offsets
                and work["offset_padded_components"] == 128 * offsets
            )
            assert (
                work["offset_uncached_sum_read_bytes"] == 256 * offsets
                and work["offset_once_per_context_sum_read_bytes"] == once_reads
            )
            assert (
                work["peak_prepared_weight_sum_bytes"]
                == work["peak_prepared_weight_sum_padded_bytes"]
                == 256 * 16 * layout.groups * layout.panels
            )
            assert (
                work["actual_encoding_values"] == 2 * 256 * source_rows
                and work["current_range_values"] == 256 * source_rows
            )
            assert (
                work["source_header_logical_bytes"] == 6 * source_rows
                and work["source_sparse_count_and_entry_bytes"] == 2 * entries
            )
        assert keys == set(arrays.files)
    return dict(logical_rows_checked=logical, source_trace_rows_checked=checked)
