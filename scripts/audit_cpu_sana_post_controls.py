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
from audit_cpu_sana_quantization import check_quality
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def check_layer(row, mode, batch_size):
    b, channels, height, width = row["input_shape"]
    assert b == 1 and channels == 512 and height % 4 == width % 4 == 0
    assert row["output_shape"] == [1, 512, height, width]
    assert row["source_mode"] == mode
    work = row["work"]
    groups, panels = 2, 4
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
    for batch in row["source_batches"]:
        count = len(batch["locations_yx"])
        assert 1 <= count <= batch_size and batch["source_placement"] == "consumer"
        assert batch["raw_patch_identity"]["shape"] == [count, channels, 6, 6]
        stripes = batch["stripes"]
        if mode == "raw-post8":
            assert stripes == []
            continue
        assert [stripe["channel_start"] for stripe in stripes] == [0, 256]
        for stripe in stripes:
            assert stripe["channels"] == 256 and stripe["mode"] == mode
            assert stripe["codes"]["shape"] == [16, 4 * count, 256]
            assert stripe["steps"]["shape"] == [16, 4 * count]
            size = 16 * 4 * count * 256
            assert stripe["current_range_values"] == size
            factor = 1 if mode == "zero-point8" else 2
            assert stripe["actual_encoding_values"] == factor * size
            actual_values += factor * size
            header_bytes = 16 * 4 * count * (5 if mode == "zero-point8" else 4)
            assert stripe["source_header_logical_bytes"] == header_bytes
            assert stripe["source_header_reference_bytes"] == 16 * 4 * count * (
                6 if mode == "zero-point8" else 4
            )
            headers += header_bytes
            if mode == "zero-point8":
                assert stripe["centers"]["dtype"] == np.dtype(np.int16).str and stripe[
                    "centers"
                ]["shape"] == [16, 4 * count]
            else:
                assert stripe["precision"]["dtype"] == np.dtype(
                    np.uint8
                ).str and stripe["precision"]["shape"] == [16, 4 * count]
                s = stripe["selection"]
                assert s["threshold"] == 8 and s["total_rows"] == 16 * 4 * count
                assert 0 <= s["refined_rows"] <= s["total_rows"]
                assert (
                    s["refined_rows"]
                    <= s["sparse_high_entries"]
                    <= 8 * s["refined_rows"]
                )
                assert s["offline_encoding_values"] == 2 * size
                assert s["proposed_lazy_fine_encoding_values"] == size
                assert (
                    s["proposed_lazy_fallback_encoding_values"]
                    == (s["total_rows"] - s["refined_rows"]) * 256
                )
                assert stripe["source_sparse_count_and_entry_bytes"] == 2 * (
                    s["refined_rows"] + s["sparse_high_entries"]
                )
                refined += s["refined_rows"]
                entries += s["sparse_high_entries"]
    if mode == "raw-post8":
        return contexts
    assert work["actual_encoding_values"] == actual_values
    assert work["current_range_values"] == 16 * windows * channels
    assert work["source_header_logical_bytes"] == headers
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
        assert work["source_sparse_count_and_entry_bytes"] == 2 * (refined + entries)
    return contexts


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
    assert [c["mode"] for c in source["cases"]] == [
        "original",
        "raw-post8",
        "zero-point8",
        "adaptive9-s8",
    ]
    assert len(set(source["selected_layers"])) == 6
    words = rows = 0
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
            assert (
                sum(r["work"]["issued_vectors"] for r in case["layers"])
                == case["issued_vectors"]
            )
            for layer in case["layers"]:
                rows += check_layer(
                    layer, case["mode"], source["settings"]["regions_per_batch"]
                )
        assert (
            actual.dtype == np.float32
            and actual.shape == expected.shape
            and np.isfinite(actual).all()
        )
        assert array_identity(actual) == case["output_identity"]
        check_quality(actual, expected, case["quality"])
        words += actual.size
    return dict(output_words_checked=words, logical_rows_checked=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "audit_cpu_sana_post_controls.py",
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
            ]
        ),
    )


if __name__ == "__main__":
    main()
