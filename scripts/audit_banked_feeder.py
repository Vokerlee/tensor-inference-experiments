#!/usr/bin/env python3
"""Independent histogram audit of saved bank counts; imports no producer code."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from math import ceil, prod
from pathlib import Path


LAYOUTS = ("linear", "fixed-skew", "kernel-skew")


def _counts(channels, kernel, dilation, banks, mode):
    cw = channels
    kz, ky, kx = kernel
    dz, dy, dx = dilation
    # Each channel group contributes complete bank rounds plus one interval.
    complete, remainder = divmod(cw, banks)
    histogram = [complete * prod(kernel)] * banks
    tap_offsets = []
    for z in range(kz):
        for y in range(ky):
            for x in range(kx):
                offset = x * dx * cw
                if mode != "linear":
                    ay, az = (kx, kx * ky) if mode == "kernel-skew" else (3, 9)
                    offset += (ay * y * dy + az * z * dz) * cw
                tap_offsets.append(offset)
                for c in range(remainder):
                    histogram[(offset + c) % banks] += 1
    total = prod(kernel) * cw
    fixed = 0
    for start in range(0, total, 128):
        touched = Counter(
            (tap_offsets[i // cw] + i % cw) % banks
            for i in range(start, min(start + 128, total))
        )
        fixed += max(touched.values())
    return dict(
        reordered=max(max(histogram), ceil(total / 128)),
        fixed_chunks=fixed,
        bus_lower_bound=ceil(total / 128),
    )


def audit(report, profile_paths):
    profiles = {}
    for path in profile_paths:
        raw = path.read_bytes()
        original = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
        if original["model"] in profiles:
            raise ValueError("duplicate profile model")
        profiles[original["model"]] = (
            dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest()),
            original["geometry"]["convolution_calls"],
        )
    if report["schema"] != "conditional-banked-feeder-v1" or len(
        report["sources"]
    ) != len(profiles):
        raise ValueError("profile identity mismatch")
    if {json.dumps(s, sort_keys=True) for s in report["sources"]} != {
        json.dumps(p[0], sort_keys=True) for p in profiles.values()
    }:
        raise ValueError("profile hashes mismatch")
    rows = {}
    for row in report["rows"]:
        key = row["model"], row["operator"], row["banks"], row["packing"]
        if key in rows:
            raise ValueError("duplicate operator configuration")
        rows[key] = row
    expected_rows, supported = 0, 0
    expected_summary = {}
    for model, (identity, operations) in profiles.items():
        for banks in (128, 256):
            for packing in (1, 2, 4):
                values = dict(
                    model=model,
                    banks=banks,
                    packing=packing,
                    convolution_macs=0,
                    supported_calls=0,
                    total_calls=len(operations),
                    affected_calls=0,
                )
                affected_macs = 0
                sums = {mode: [0, 0] for mode in LAYOUTS}
                for index, op in enumerate(operations):
                    row = rows[model, index, banks, packing]
                    expected_rows += 1
                    c, n = op["channels"], op["outputs"]
                    kernel = ((1,) if op["dimensions"] == 2 else ()) + tuple(
                        op["kernel"]
                    )
                    dilation = ((1,) if op["dimensions"] == 2 else ()) + tuple(
                        op["dilation"]
                    )
                    points = op["output_shape"][0] * prod(op["output_shape"][2:])
                    assert op["macs"] == points * n * (c // op["groups"]) * prod(kernel)
                    assert (
                        row["source"] == identity
                        and row["name"] == op["name"]
                        and row["macs"] == op["macs"]
                    )
                    assert (
                        row["channels"],
                        row["outputs"],
                        tuple(row["kernel"]),
                        tuple(row["dilation"]),
                    ) == (c, n, kernel, dilation)
                    values["convolution_macs"] += op["macs"]
                    valid = op["groups"] == 1 and c % packing == 0
                    assert row["supported"] == valid
                    if not valid:
                        continue
                    supported += 1
                    values["supported_calls"] += 1
                    counts = {
                        mode: _counts(c // packing, kernel, dilation, banks, mode)
                        for mode in LAYOUTS
                    }
                    assert row["phase_counts"] == counts
                    assert row["output_points"] == points and row[
                        "output_panels"
                    ] == ceil(n / 128)
                    assert row["bank_word_bytes"] == 2 and row["bus_bytes"] == 256
                    assert row["word_requests"] == prod(kernel) * c // packing
                    assert (
                        row["whole_window_repack_payload_bytes"]
                        == 2 * row["word_requests"]
                    )
                    if (
                        counts["kernel-skew"]["reordered"]
                        < counts["linear"]["reordered"]
                    ):
                        values["affected_calls"] += 1
                        affected_macs += op["macs"]
                    for mode in LAYOUTS:
                        phases = counts[mode]["reordered"] * points
                        sums[mode][0] += phases
                        sums[mode][1] += phases * ceil(n / 128)
                values["affected_mac_fraction"] = (
                    affected_macs / values["convolution_macs"]
                )
                for mode in LAYOUTS:
                    values[mode] = dict(
                        full_window_phases=sums[mode][0],
                        per_output_panel_phases=sums[mode][1],
                    )
                values["full_window_phase_reduction"] = (
                    1 - sums["kernel-skew"][0] / sums["linear"][0]
                )
                expected_summary[model, banks, packing] = values
    assert len(rows) == expected_rows
    summaries = {(r["model"], r["banks"], r["packing"]): r for r in report["summary"]}
    assert len(summaries) == len(report["summary"])
    assert summaries == expected_summary
    return dict(
        status="pass",
        operator_configurations=expected_rows,
        supported_configurations=supported,
        summaries=len(summaries),
        scope="Counts, source hashes and geometry denominators; not physical timing, energy or schedule replay",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--profiles", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("audit output must be new")
    report = json.loads(args.report.read_bytes())
    assert set(report["source_sha256"]) == {
        "banked_feeder.py",
        "profile_banked_feeder.py",
    }
    for name, digest in report["source_sha256"].items():
        if name not in ("banked_feeder.py", "profile_banked_feeder.py"):
            raise ValueError("unexpected producer source")
        assert (
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            == digest
        )
    result = audit(report, args.profiles)
    result.update(
        report_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest(),
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    args.output.mkdir(parents=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
