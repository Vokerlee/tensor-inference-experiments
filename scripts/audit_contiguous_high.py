"""Independent affine9 arithmetic and execution-count audit of native row screens.

Does not import the HIGH scheduler or producer screen. Quantizer outputs are
checked against separate containing-range arithmetic in small K-group chunks.
No additional matrix products are used, including in the offline audit.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_bounded_ltx_refinement import direct_sources
from experiment_evidence import complete_report, save_report, source_provenance
from unsigned_affine9 import encode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py",
    "audit_bounded_ltx_refinement.py", "bounded_bf16_parameters.py",
    "unsigned_affine9.py", "post_affine_control.py", "producer_affine_quant.py",
)


def reference_work(raw, low, centers, *, complement, live):
    counts = dict(
        rows=len(raw), dense_vectors=0, direct_sparse_steps=0, delta_steps=0,
        delta_rows=0, exact_reuse_rows=0, zero_rows=0, tail_complement_rows=0,
        source_xor_bits=0, source_polarity_reject_rows=0,
        source_signed_transition_tests=0, source_history_write_bytes=0,
        baseline_dense_vectors=0, baseline_sparse_steps=0,
        baseline_proposed_packet_bytes=0, proposed_packet_bytes=0,
        maximum_delta_chain=0, low_vectors=int(low.sum()),
        original_offset_rows=int(np.count_nonzero(centers)), offset_rows=0,
        added_offset_rows=0, removed_offset_rows=0,
    )
    previous = None
    previous_polarity = 0
    chain = 0
    for row, bits in enumerate(raw):
        degree = int(bits.sum())
        polarity = int(complement and len(bits) - degree <= 4 and degree > 4)
        current = bits.astype(np.int16) - polarity
        degree = int(np.count_nonzero(current))
        counts["tail_complement_rows"] += polarity
        original_offset = int(centers[row])
        offset = original_offset + 256 * polarity
        counts["offset_rows"] += offset != 0
        counts["added_offset_rows"] += original_offset == 0 and offset != 0
        counts["removed_offset_rows"] += original_offset != 0 and offset == 0
        dense = degree > 4
        counts["baseline_dense_vectors"] += dense
        counts["baseline_sparse_steps"] += degree if 0 < degree <= 4 else 0
        packet = 1 if not degree else 1 + len(bits) // 8 if dense else 2 + degree
        counts["baseline_proposed_packet_bytes"] += packet
        use_delta = False
        changed = 0
        if live and degree and previous is not None:
            if polarity == previous_polarity:
                counts["source_xor_bits"] += len(bits)
            else:
                counts["source_polarity_reject_rows"] += 1
            changed = int(np.count_nonzero(current - previous))
            use_delta = changed <= 4 and changed < degree
        if use_delta:
            counts["delta_rows"] += 1
            counts["delta_steps"] += changed
            counts["exact_reuse_rows"] += changed == 0
            packet = 2 + changed + int(changed > 0)
            chain += 1
        else:
            counts["dense_vectors"] += dense
            counts["direct_sparse_steps"] += degree if 0 < degree <= 4 else 0
            counts["zero_rows"] += degree == 0
            if degree:
                chain = 0
        counts["maximum_delta_chain"] = max(counts["maximum_delta_chain"], chain)
        counts["proposed_packet_bytes"] += packet
        if live and degree:
            previous = current
            previous_polarity = polarity
            counts["source_history_write_bytes"] += len(bits) // 8 + int(complement)
    counts["array_vectors"] = counts["low_vectors"] + counts["dense_vectors"]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--capture", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    report = json.loads(args.source.read_text())
    if report["status"] != "complete":
        raise ValueError("a complete consecutive-source screen is required")
    captures = {}
    for directory in args.capture:
        parent = complete_report(directory)
        assert any(p["report_sha256"] == digest(directory / "report.json") for p in report["parents"])
        for call in parent["calls"]:
            key = (call["step"], call["block"], call["operation"])
            assert key not in captures
            captures[key] = (directory, call)
    checks = []
    for entry in report["entries"]:
        key = (entry["step"], entry["block"], entry["operation"])
        directory, call = captures[key]
        path = directory / call["arrays"]
        assert digest(path) == call["arrays_sha256"] == entry["arrays_sha256"]
        with np.load(path) as data:
            assert array_identity(data["bf16_bits"]) == call["bf16_bits_identity"]
            values = (data["bf16_bits"].astype(np.uint32) << 16).view(np.float32)
        batch, tokens, width = values.shape
        high = np.empty((batch, tokens, width // 256, 256), np.uint8)
        low = np.empty(high.shape[:-1], bool)
        centers = np.empty(high.shape[:-1], np.int16)
        for b in range(batch):
            for k in range(width // 256):
                chunk = values[b:b + 1, :, k * 256:(k + 1) * 256].copy()
                expected = direct_sources(chunk)["uniform-affine9-unsigned"]
                subject = encode(chunk)
                for actual, independent in zip((subject.codes, subject.steps, subject.centers), expected, strict=True):
                    np.testing.assert_array_equal(actual, independent)
                high[b, :, k] = (expected[0][0] >> 8).astype(np.uint8)
                low[b, :, k] = np.any(expected[0][0] & 255, axis=-1)
                centers[b, :, k] = expected[2][0]
        groups_checked = 0
        for control in entry["controls"]:
            path = args.source.parent / control["details"]
            assert digest(path) == control["details_sha256"]
            with gzip.open(path, "rt") as stream:
                detail = json.load(stream)
            assert detail["source_identity"] == control["source_identity"] == array_identity(values)
            assert detail["tile"] == control["tile"] and detail["sampled"] == control["sampled"]
            expected_keys = set()
            selected = np.rint(np.linspace(0, batch * tokens - 1, 4)).astype(int)
            for b in range(batch):
                rows = selected[selected // tokens == b] % tokens if control["sampled"] else np.arange(tokens)
                for k in range(width // 256):
                    expected_keys.update((b, k, int(rows[start])) for start in range(0, len(rows), control["tile"]))
            for case, summary in zip(detail["cases"], control["cases"], strict=True):
                assert case["statistics"] == summary["statistics"]
                assert (case["tail_complement"], case["live"]) == (summary["tail_complement"], summary["live"])
                seen = set()
                totals = {}
                for group in case["groups"]:
                    b, k, first = group["batch"], group["k_group"], group["first_row"]
                    assert (b, k, first) not in seen
                    seen.add((b, k, first))
                    rows = selected[selected // tokens == b] % tokens if control["sampled"] else np.arange(first, min(first + control["tile"], tokens))
                    assert len(rows) == group["row_count"]
                    raw = high[b, rows, k]
                    histogram = np.bincount(np.count_nonzero(raw[1:] != raw[:-1], axis=-1), minlength=257)
                    assert histogram.tolist() == group["adjacent_high_distance"]
                    expected = reference_work(raw, low[b, rows, k], centers[b, rows, k], complement=case["tail_complement"], live=case["live"])
                    for name, value in expected.items():
                        assert group["statistics"][name] == value, (key, name)
                    for name, value in group["statistics"].items():
                        totals[name] = max(totals.get(name, 0), value) if name.startswith(("maximum", "minimum")) else totals.get(name, 0) + value
                    groups_checked += 1
                assert seen == expected_keys
                assert totals == summary["statistics"]
        checks.append(dict(step=key[0], block=key[1], operation=key[2], values=int(values.size), groups_checked=groups_checked, all_independent_checks_match=True))
        print("AUDIT", *key, flush=True)
    assert len(checks) == len(captures)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", dict(status="complete", scope=__doc__, **provenance, source_report_sha256=digest(args.source), entries=checks))


if __name__ == "__main__":
    main()
