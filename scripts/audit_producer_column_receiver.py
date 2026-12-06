"""Independent first-stage integer columns and frozen receiving-output checks.

Expected source codes, common exponents and horizontal columns use separate
source-side oracles. Small4x4 matrix expressions are offline transform oracles,
not extra deployed/controller receiving products. No weights are loaded here.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from producer_exact_audit import B, pixel_codes, windows

ROOT = Path(__file__).resolve().parents[1]


def expected_columns(patches):
    code, e = pixel_codes(patches)
    q, meta = windows(code), windows(e)
    result = []
    m = len(q)
    channels = patches.shape[1]
    for first in range(0, channels, 256):
        k = min(256, channels - first)
        groups = (k + 127) // 128
        cells = q[:, first : first + groups * 128]
        exponent = meta[:, first // 128 : first // 128 + groups]
        active = np.any(cells.reshape(m, groups, 128, 4, 4) != 0, axis=2)
        high = np.where(active, exponent, -10000).max((1, 2, 3))
        low = np.where(active, exponent, 10000).min((1, 2, 3))
        nonzero = active.any((1, 2, 3))
        common = np.where(nonzero, np.maximum(low, high - 6), 0)
        live = cells[:, :k]
        shift = np.repeat(exponent, 128, axis=1)[:, :k] - common[:, None, None, None]
        shift = np.where(live != 0, shift, 0)
        aligned = np.rint(np.ldexp(live.astype(np.float64), shift)).astype(np.int32)
        horizontal = aligned @ B.T
        records = []
        observed = Counter()
        bound = np.where(nonzero, 9 + high - common, 0)
        assert np.all((bound == 0) | ((bound >= 9) & (bound <= 15)))
        for column in range(4):
            value = horizontal[:, :, :, column].transpose(0, 2, 1).astype(np.int16)
            peak = np.abs(value).max((1, 2))
            width = np.array([int(v).bit_length() + 1 if v else 0 for v in peak])
            assert np.all(width <= bound)
            observed.update(map(int, width))
            records.append(
                dict(
                    column=column,
                    values=array_identity(value),
                    maximum_absolute_value=int(peak.max()),
                )
            )
        result.append(
            dict(
                channel_start=first,
                columns=records,
                values=4 * m * 4 * k,
                metadata_bound_width_histogram=dict(
                    sorted(Counter(map(int, bound)).items())
                ),
                observed_column_row_width_histogram=dict(sorted(observed.items())),
                hypothetical_bound_payload_bits_per_column=int(4 * k * bound.sum()),
                hypothetical_width_metadata_bits=3 * m,
                fixed_i16_column_cache_bits=4 * m * k * 16,
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "audit_producer_column_receiver.py",
            "producer_exact_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert (
        source["status"] == "complete"
        and source["full_48_operator_coverage"]
        and len(source["operators"]) == 48
    )
    assert (
        source["settings"]["column_cache"] and source["settings"]["zero_aware_headers"]
    )
    assert not source["experiments"]["dirty"]
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    path = ROOT / source["reference_composition"]
    assert digest(path) == source["reference_composition_sha256"]
    old = json.loads(path.read_text())
    assert old["status"] == "complete" and old["settings"]["zero_aware_headers"]
    assert (
        not old["settings"].get("column_cache", False) and len(old["operators"]) == 48
    )
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "Independent source/common-grid and first-stage hashes; receiving-product/output hashes are checked against the prior executed composition, not independently recomputed here.",
            "Same frozen48operators, not complete neural inference, semantic quality, physical column packing/ports, target cycles or energy.",
            "First-stage width histograms and metadata-derived payload bounds are offline diagnostics. The executed cache remains fixed INT16; variable-width packing and its writer/decoder/metadata service are NOT implemented or credited.",
        ]
    )
    save_report(output / "report.json", report)
    for op, before in zip(source["operators"], old["operators"], strict=True):
        for key in (
            "capture",
            "layer",
            "source_arrays_sha256",
            "weight_fp32_sha256",
            "bias_fp32_sha256",
            "partials",
            "metrics",
            "output_identity",
            "zero_header_source",
        ):
            assert op[key] == before[key]
        path = ROOT / op["source_arrays"]
        assert digest(path) == op["source_arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            patches = arrays["patches"]
        expected = expected_columns(patches)
        for panel, previous in zip(op["panels"], before["panels"], strict=True):
            for key, value in previous.items():
                assert panel[key] == (
                    value // 2 if key == "transform_scratch_bytes" else value
                )
            assert panel["producer_column_cache_bytes"] == 8 * panel["windows"] * min(
                patches.shape[1], 256
            )
            assert len(panel["producer_columns"]) == len(expected) == panel["groups"]
            for group, wanted in zip(panel["producer_columns"], expected, strict=True):
                assert group == dict(
                    channel_start=wanted["channel_start"], columns=wanted["columns"]
                )
        for key, value in before["work"].items():
            expected_work = (
                value // 2
                if key == "alignment_source_value_reads"
                else (value // 3 * 2 if key == "transform_scalar_additions" else value)
            )
            assert op["work"][key] == expected_work
        writes = sum(g["values"] for g in expected) * len(op["panels"])
        assert op["work"]["column_i16_writes"] == writes
        assert op["work"]["column_i16_reads"] == 2 * writes
        assert op["work"]["columns_prepared"] == 4 * len(expected) * len(op["panels"])
        report["operators"].append(
            dict(
                capture=op["capture"],
                layer=op["layer"],
                column_values_checked=writes,
                output_panels=len(op["panels"]),
                groups=expected,
            )
        )
        save_report(output / "report.json", report)
        print(
            json.dumps(
                dict(
                    layer=op["layer"],
                    columns=op["work"]["columns_prepared"],
                    values_checked=writes,
                )
            ),
            flush=True,
        )
    report.update(
        status="complete",
        column_values_checked=sum(
            o["column_values_checked"] for o in report["operators"]
        ),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
