"""Independently recompute saved decoder quality and logical product counts.

Uses NumPy BF16 round-to-nearest-even, not the producing Torch score or adapter.
This verifies evidence accounting, not an independent neural-network forward.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def bf16(values):
    a = np.asarray(values, dtype=np.float32)
    assert np.isfinite(a).all()
    u = a.view(np.uint32)
    rounded = (u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.astype(np.uint32).view(np.float32)


def image(values):
    return np.clip(bf16(bf16(bf16(values) * np.float32(0.5)) + np.float32(0.5)), 0, 1)


def check_quality(actual, expected, record):
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    squared = np.square(delta)
    mse = float(
        np.square(
            image(actual).astype(np.float64) - image(expected).astype(np.float64)
        ).mean()
    )
    values = dict(
        raw_relative_l2=float(
            np.sqrt(squared.sum() / np.square(expected.astype(np.float64)).sum())
        ),
        raw_mse=float(squared.mean()),
        raw_max_abs=float(np.abs(delta).max()),
        image_mse=mse,
        image_psnr_db=-10 * float(np.log10(mse)) if mse else None,
    )
    assert set(values) == set(record)
    for key, value in values.items():
        if value is None:
            assert record[key] is None
        else:
            assert np.isclose(value, record[key], rtol=2e-14, atol=1e-20), key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "audit_cpu_sana_quantization.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and not source["experiments"]["dirty"]
    for name, value in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == value
    rp = ROOT / source["reference_report"]
    assert digest(rp) == source["reference_sha256"]
    reference = json.loads(rp.read_text())
    ap = rp.parent / reference["arrays"]
    assert digest(ap) == reference["arrays_sha256"]
    for k in ("batch_proof", "scope_report"):
        assert digest(ROOT / source[k]) == source[k + "_sha256"]
    with np.load(ap, allow_pickle=False) as arrays:
        expected = arrays["raw"]
    layers = source["selected_layers"]
    assert len(layers) == len(set(layers)) == 6
    assert [c["mode"] for c in source["cases"]] == [
        "original",
        "raw-post8",
        "producer-pre8",
    ]
    checked_words = checked_rows = 0
    for case in source["cases"]:
        assert case["status"] == "complete"
        if case["mode"] == "original":
            actual = expected
        else:
            path = args.source.parent / case["arrays"]
            assert digest(path) == case["arrays_sha256"]
            with np.load(path, allow_pickle=False) as arrays:
                actual = arrays["raw"]
        assert (
            actual.dtype == np.float32
            and actual.shape == expected.shape
            and np.isfinite(actual).all()
        )
        assert array_identity(actual) == case["output_identity"]
        check_quality(actual, expected, case["quality"])
        checked_words += actual.size
        assert {r["layer"] for r in case["layers"]} == (
            set() if case["mode"] == "original" else set(layers)
        )
        assert len(case["layers"]) == (0 if case["mode"] == "original" else 6)
        issued = twos = 0
        for row in case["layers"]:
            b, c, h, w = row["input_shape"]
            ob, n, oh, ow = row["output_shape"]
            assert (
                b == ob == 1
                and c == n == 512
                and (h, w) == (oh, ow)
                and h % 4 == w % 4 == 0
            )
            d = row["work"]
            contexts = (
                16 * (h // 2) * (w // 2) * ((c + 255) // 256) * ((n + 127) // 128)
            )
            z, o, t = (
                d["actual_" + kind + "_product_rows"] for kind in ("zero", "one", "two")
            )
            assert (
                min(z, o, t) >= 0
                and z + o + t == contexts == d["merged_coordinate_vectors"]
            )
            assert (
                o + 2 * t == d["issued_vectors"] == d["low_vectors"] + d["high_vectors"]
            )
            assert d["paired_merge_scalar_additions"] == 128 * t
            assert (
                max(d["zero_coordinate_rows"], d["zero_weight_coordinate_rows"])
                <= z
                <= d["zero_coordinate_rows"] + d["zero_weight_coordinate_rows"]
            )
            if case["mode"] == "raw-post8":
                assert t == d["high_vectors"] == 0
            issued += d["issued_vectors"]
            twos += t
            checked_rows += contexts
        assert issued == case["issued_vectors"] and twos == case["two_product_rows"]
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            **provenance,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_report_sha256=digest(args.source),
            cases_checked=3,
            output_words_checked=checked_words,
            logical_rows_checked=checked_rows,
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Independent saved-array quality/count audit only; source Torch forward is not re-executed and target energy/latency/novelty are not established."
            ]
        ),
    )


if __name__ == "__main__":
    main()
