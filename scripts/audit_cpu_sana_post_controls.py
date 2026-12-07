"""Independent saved-output quality and post-control work-ledger audit.

No neural forward, quantizer or receiving-product executor is imported. Source
hashes bind the run; hash-only row metadata cannot independently reproduce its
numerical encodings, target bank schedule or physical energy.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_binary_post_rows import (
    POLICIES as BINARY_MODES,
    check_case as check_binary_case,
)
from audit_range_carry_rows import (
    POLICIES as RANGE_MODES,
    check_case as check_range_case,
)
from audit_cpu_sana_quantization import check_quality
from audit_service_refinement_rows import (
    POLICIES as SERVICE_MODES,
    check_case as check_service_case,
)
from experiment_evidence import save_report, source_provenance
from post_control_geometry import geometry

ROOT = Path(__file__).resolve().parents[1]
NORMALIZED_MODES = {"normalized8": 0, "normalized9-s4": 4, "normalized9-s8": 8}


def check_normalized_frontend(stripe, rows):
    """Independent count/identity schema, without importing the source encoder.

    Hash-only identities do not recover actual scales, reciprocal values or
    source codes. The separate frozen-source audit checks their arithmetic.
    """
    size = rows * 256
    expected = dict(
        current_range_values=size,
        reciprocal_values=rows,
        fp32_normalization_products=size,
        normalized_fp32_bit_decoded_values=size,
        integer_query_values=2 * size,
        actual_carrier_container_bytes=2 * size,
        proposed_packed_carrier_bytes=352 * rows,
        reference_normalized_array_bytes=4 * size,
        reference_candidate_code_bytes=8 * size,
        source_rows=rows,
    )
    for key, value in expected.items():
        assert stripe["frontend"][key] == value, key
    for key in ("coarse_scales", "reciprocals"):
        assert stripe[key]["dtype"] == np.dtype(np.float32).str
        assert stripe[key]["shape"] == stripe["steps"]["shape"]
    return {
        key: value for key, value in expected.items() if key != "current_range_values"
    }


def check_layer(row, mode, batch_size):
    service = mode in SERVICE_MODES
    normalized = mode in NORMALIZED_MODES
    threshold = NORMALIZED_MODES[mode] if normalized else 8 if service else None
    layout = geometry(row)
    channels, height, width = layout.channels, layout.height, layout.width
    assert row["source_mode"] == mode
    work = row["work"]
    groups, panels = layout.groups, layout.panels
    windows = (height // 2) * (width // 2)
    contexts = 16 * windows * groups * panels
    assert work["merged_coordinate_vectors"] == contexts
    assert (
        work["high_vectors"]
        == work["actual_two_product_rows"]
        == work["paired_merge_scalar_additions"]
        == 0
    )
    assert (
        work["issued_vectors"] == work["low_vectors"] == work["actual_one_product_rows"]
    )
    assert (
        work["actual_zero_product_rows"] + work["actual_one_product_rows"] == contexts
    )
    assert work["zero_weight_coordinate_rows"] == 0
    assert work["zero_coordinate_rows"] == work["actual_zero_product_rows"]
    locations = [(y, x) for y in range(0, height, 4) for x in range(0, width, 4)]
    assert [
        tuple(p) for batch in row["source_batches"] for p in batch["locations_yx"]
    ] == locations
    refined = entries = actual_values = headers = 0
    frontend = {}
    reference_headers = 0
    for batch in row["source_batches"]:
        count = len(batch["locations_yx"])
        assert 1 <= count <= batch_size and batch["source_placement"] == "consumer"
        assert batch["raw_patch_identity"]["shape"] == [count, channels, 6, 6]
        stripes = batch["stripes"]
        if mode == "raw-post8":
            assert stripes == []
            continue
        assert [stripe["channel_start"] for stripe in stripes] == layout.starts
        for stripe in stripes:
            assert stripe["channels"] == 256 and stripe["mode"] == mode
            assert stripe["codes"]["shape"] == [16, 4 * count, 256]
            assert stripe["steps"]["shape"] == [16, 4 * count]
            size = 16 * 4 * count * 256
            assert stripe["current_range_values"] == size
            factor = 1 if mode == "zero-point8" or normalized else 2
            assert stripe["actual_encoding_values"] == factor * size
            actual_values += factor * size
            header_bytes = (
                16
                * 4
                * count
                * (
                    5
                    if mode == "zero-point8"
                    or service
                    or (normalized and threshold > 0)
                    else 4
                )
            )
            assert stripe["source_header_logical_bytes"] == header_bytes
            assert stripe["source_header_reference_bytes"] == 16 * 4 * count * (
                6 if mode == "zero-point8" else 5 if service or normalized else 4
            )
            reference_headers += stripe["source_header_reference_bytes"]
            headers += header_bytes
            if normalized:
                for key, value in check_normalized_frontend(
                    stripe, 16 * 4 * count
                ).items():
                    frontend[key] = frontend.get(key, 0) + value
            if mode == "zero-point8":
                assert stripe["centers"]["dtype"] == np.dtype(np.int16).str and stripe[
                    "centers"
                ]["shape"] == [16, 4 * count]
            else:
                assert stripe["precision"]["dtype"] == np.dtype(
                    np.uint8
                ).str and stripe["precision"]["shape"] == [16, 4 * count]
                s = stripe["selection"]
                assert (
                    s["threshold"]
                    == (threshold if service or normalized else int(mode[-1]))
                    and s["total_rows"] == 16 * 4 * count
                )
                assert 0 <= s["refined_rows"] <= s["total_rows"]
                assert (
                    s["refined_rows"]
                    <= s["sparse_high_entries"]
                    <= (threshold if service or normalized else int(mode[-1]))
                    * s["refined_rows"]
                )
                assert s["offline_encoding_values"] == 2 * size
                assert s["proposed_lazy_fine_encoding_values"] == size
                assert (
                    s["proposed_lazy_fallback_encoding_values"]
                    == (s["total_rows"] - s["refined_rows"]) * 256
                )
                assert stripe["source_sparse_count_and_entry_bytes"] == 2 * (
                    (0 if service or normalized else s["refined_rows"])
                    + s["sparse_high_entries"]
                )
                refined += s["refined_rows"]
                entries += s["sparse_high_entries"]
    if mode == "raw-post8":
        return contexts
    assert work["actual_encoding_values"] == actual_values
    assert work["current_range_values"] == 16 * windows * channels
    assert work["source_header_logical_bytes"] == headers
    if normalized:
        assert work["source_header_reference_bytes"] == reference_headers
        for key, value in frontend.items():
            assert work[key] == value, key
    if mode == "zero-point8":
        assert 0 <= work["correction_vectors"] <= contexts
        assert work["padded_correction_components"] == 128 * work["correction_vectors"]
        assert (
            work["uncached_weight_sum_read_bytes"] == 256 * work["correction_vectors"]
        )
        assert (
            work["peak_prepared_weight_sum_bytes"]
            == work["peak_prepared_weight_sum_padded_bytes"]
            == 256 * 16 * groups * panels
        )
        assert (
            0
            <= work["once_per_context_weight_sum_read_bytes"]
            <= 256 * 16 * groups * panels * len(row["source_batches"])
        )
    else:
        assert (
            work["peak_prepared_weight_sum_bytes"]
            == work["peak_prepared_weight_sum_padded_bytes"]
            == 0
        )
        assert work["sparse_correction_vectors"] == refined * panels
        assert work["padded_vector_correction_steps"] == entries * panels
        assert work["rhs_row_read_bytes"] == 128 * entries * panels
        assert work["source_sparse_count_and_entry_bytes"] == 2 * (
            (0 if service or normalized else refined) + entries
        )
    return contexts


def check_row_trace(path, case):
    trace = case["row_trace"]
    arrays_path = path.parent / trace["arrays"]
    assert digest(arrays_path) == trace["arrays_sha256"]
    assert [r["layer"] for r in trace["layers"]] == [r["layer"] for r in case["layers"]]
    checked = 0
    threshold = (
        NORMALIZED_MODES[case["mode"]]
        if case["mode"] in NORMALIZED_MODES
        else int(case["mode"][-1])
    )
    keys = set()
    with np.load(arrays_path, allow_pickle=False) as arrays:
        for indexed, layer in zip(trace["layers"], case["layers"], strict=True):
            assert [b["locations_yx"] for b in indexed["batches"]] == [
                b["locations_yx"] for b in layer["source_batches"]
            ]
            layout = geometry(layer)
            assert [g["channel_start"] for g in indexed["groups"]] == layout.starts
            total_windows = sum(b["windows"] for b in indexed["batches"])
            live_count = entries = 0
            for group_index, group in enumerate(indexed["groups"]):
                values = {}
                for field, dtype in (
                    ("selected_degree", np.uint8),
                    ("candidate_degree", np.uint16),
                    ("live", np.uint8),
                ):
                    meta = group["arrays"][field]
                    value = arrays[meta["key"]]
                    assert meta["key"] not in keys
                    keys.add(meta["key"])
                    assert array_identity(value) == meta["identity"]
                    assert value.dtype == dtype and value.shape == (16, total_windows)
                    values[field] = value
                selected, candidate, live = (
                    values[k] for k in ("selected_degree", "candidate_degree", "live")
                )
                assert np.all(candidate <= 256) and np.all(live <= 1)
                expected = np.where(
                    (candidate > 0) & (candidate <= threshold), candidate, 0
                )
                np.testing.assert_array_equal(selected, expected)
                assert np.all((selected > 0) <= live)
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
                    s = selected[:, start:end]
                    c = candidate[:, start:end]
                    assert (
                        np.bincount(s.ravel(), minlength=9).tolist()
                        == stripe["selected_degree_histogram"]
                    )
                    assert (
                        np.bincount(c.ravel(), minlength=257).tolist()
                        == stripe["candidate_degree_histogram"]
                    )
                    assert np.count_nonzero(s) == stripe["selection"]["refined_rows"]
                    assert int(s.sum()) == stripe["selection"]["sparse_high_entries"]
                    precision = np.where(s > 0, 9, 8).astype(np.uint8)
                    assert array_identity(precision) == stripe["precision"]
                    start = end
                assert start == total_windows
                live_count += int(live.sum())
                entries += int(selected.sum())
                checked += selected.size
            assert layout.panels * live_count == layer["work"]["issued_vectors"]
            assert (
                layout.panels * entries
                == layer["work"]["padded_vector_correction_steps"]
            )
        assert keys == set(arrays.files)
    return checked


def audit(path, root=ROOT):
    source = json.loads(path.read_text())
    assert source["status"] == "complete" and not source["experiments"]["dirty"]
    for name, value in source["source_sha256"].items():
        assert digest(root / "scripts" / name) == value
    for field in ("baseline_report", "reference_report", "batch_proof", "scope_report"):
        key = (
            field.replace("_report", "") + "_sha256"
            if field in ("baseline_report", "reference_report")
            else field + "_sha256"
        )
        assert digest(root / source[field]) == source[key]
    rp = root / source["reference_report"]
    reference = json.loads(rp.read_text())
    ap = rp.parent / reference["arrays"]
    assert digest(ap) == reference["arrays_sha256"]
    with np.load(ap, allow_pickle=False) as arrays:
        expected = arrays["raw"]
    limits = source["settings"].get("degree_limits", [8])
    assert len(set(limits)) == len(limits) and all(d in (1, 2, 4, 8) for d in limits)
    expected_modes = [
        "original",
        "raw-post8",
        "zero-point8",
        *(f"adaptive9-s{d}" for d in limits),
    ]
    ranges = source["settings"].get(
        "range_policies",
        list(RANGE_MODES) if source["settings"].get("range_carry") else [],
    )
    assert len(set(ranges)) == len(ranges) and all(m in RANGE_MODES for m in ranges)
    if source["settings"].get("range_carry"):
        assert ranges == list(RANGE_MODES)
    expected_modes.extend(ranges)
    service_policies = source["settings"].get("service_policies", [])
    assert len(set(service_policies)) == len(service_policies) and all(
        m in SERVICE_MODES for m in service_policies
    )
    expected_modes.extend(service_policies)
    binary_policies = source["settings"].get("binary_policies", [])
    assert len(set(binary_policies)) == len(binary_policies) and all(
        mode in BINARY_MODES for mode in binary_policies
    )
    expected_modes.extend(binary_policies)
    normalized_policies = source["settings"].get("normalized_policies", [])
    assert len(set(normalized_policies)) == len(normalized_policies) and all(
        mode in NORMALIZED_MODES for mode in normalized_policies
    )
    assert not normalized_policies or source["settings"].get("record_rows") is True
    expected_modes.extend(normalized_policies)
    assert [c["mode"] for c in source["cases"]] == expected_modes
    scope = json.loads((root / source["scope_report"]).read_text())
    operator_scope = source["settings"].get("operator_scope", "ordinary-c512")
    assert operator_scope in ("ordinary-c512", "ordinary-full-k")
    expected_selection = []
    for key, contract in scope["contracts"].items():
        c, n = contract["shape"]["channels"], contract["shape"]["outputs"]
        if len(contract["active_planes"]) != 16 or not all(contract["active_planes"]):
            continue
        if operator_scope == "ordinary-c512":
            if c != 512 or n != 512:
                continue
        elif c < 256 or c % 256 or n % 128:
            continue
        crop = reference["crop"]
        latent = crop["latent_size"]
        oh, ow = crop["original_input_shape"][-2:]
        height, rh = divmod(contract["shape"]["height"] * latent, oh)
        width, rw = divmod(contract["shape"]["width"] * latent, ow)
        assert rh == rw == 0
        for name in contract["layers"]:
            expected_selection.append(
                dict(
                    layer=name,
                    contract=key,
                    input_shape=[1, c, height, width],
                    output_shape=[1, n, height, width],
                )
            )
    assert source["selected_layers"] == [r["layer"] for r in expected_selection]
    assert len(set(source["selected_layers"])) == (
        6 if operator_scope == "ordinary-c512" else 12
    )
    if "operator_selection" in source:
        assert source["operator_selection"]["scope"] == operator_scope
        assert source["operator_selection"]["layers"] == expected_selection
    else:
        assert operator_scope == "ordinary-c512"
    baseline = json.loads((root / source["baseline_report"]).read_text())
    same_scope = source["selected_layers"] == baseline["selected_layers"]
    assert source.get("baseline_scope_matches", same_scope) == same_scope

    words = rows = trace_rows = 0
    for case in source["cases"]:
        assert case["status"] == "complete"
        if case["mode"] == "original":
            actual = expected
            assert case["layers"] == [] and case["issued_vectors"] == 0
        else:
            cp = path.parent / case["arrays"]
            assert digest(cp) == case["arrays_sha256"]
            with np.load(cp, allow_pickle=False) as arrays:
                actual = arrays["raw"]
            assert [r["layer"] for r in case["layers"]] == source["selected_layers"]
            for row, selected in zip(case["layers"], expected_selection, strict=True):
                assert row["input_shape"] == selected["input_shape"]
                assert row["output_shape"] == selected["output_shape"]
            assert (
                sum(r["work"]["issued_vectors"] for r in case["layers"])
                == case["issued_vectors"]
            )
            if case["mode"] in BINARY_MODES:
                verified = check_binary_case(
                    path, case, source["settings"]["regions_per_batch"]
                )
                rows += verified["logical_rows_checked"]
                trace_rows += verified["source_trace_rows_checked"]
            elif case["mode"] in RANGE_MODES:
                verified = check_range_case(
                    path, case, source["settings"]["regions_per_batch"]
                )
                rows += verified["logical_rows_checked"]
                trace_rows += verified["source_trace_rows_checked"]
            else:
                for layer in case["layers"]:
                    rows += check_layer(
                        layer, case["mode"], source["settings"]["regions_per_batch"]
                    )
            if case["mode"] in SERVICE_MODES:
                trace_rows += check_service_case(path, case)
            if source["settings"].get("record_rows") and (
                case["mode"].startswith("adaptive9-")
                or case["mode"] in NORMALIZED_MODES
            ):
                trace_rows += check_row_trace(path, case)
        assert (
            actual.dtype == np.float32
            and actual.shape == expected.shape
            and np.isfinite(actual).all()
        )
        assert array_identity(actual) == case["output_identity"]
        check_quality(actual, expected, case["quality"])
        words += actual.size
    return dict(
        output_words_checked=words,
        logical_rows_checked=rows,
        source_trace_rows_checked=trace_rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "audit_cpu_sana_post_controls.py",
            "audit_binary_post_rows.py",
            "audit_range_carry_rows.py",
            "audit_service_refinement_rows.py",
            "post_control_geometry.py",
            "audit_cpu_sana_quantization.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    result = audit(args.source)
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            **provenance,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_sha256_report=digest(args.source),
            **result,
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Saved quality/count consistency only; not an independent neural forward, source encoder, physical memory/energy model or novelty proof."
            ],
        ),
    )


if __name__ == "__main__":
    main()
