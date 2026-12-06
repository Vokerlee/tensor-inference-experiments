"""Independent source/common-grid reconstruction for tagged header readiness.

The metadata-only function is called as the system under test. Expected codes,
exponents, active cells and common grids are computed from separate source-side
oracles. No weights or receiving products are loaded/recomputed by this audit.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from producer_exact_audit import pixel_codes
from producer_zero_headers import prepare_headers as candidate_headers

ROOT = Path(__file__).resolve().parents[1]
ZERO = -32768


def expected_common(code_windows, exponent_windows):
    groups = code_windows.shape[1] // 128
    common = []
    for row in range(len(code_windows)):
        live = []
        for group in range(groups):
            for y in range(4):
                for x in range(4):
                    if np.any(code_windows[row, group * 128 : (group + 1) * 128, y, x]):
                        live.append(int(exponent_windows[row, group, y, x]))
        common.append(max(min(live), max(live) - 6) if live else 0)
    return np.array(common, np.int16)


def audit_operator(op, old):
    path = ROOT / op["source_arrays"]
    assert digest(path) == op["source_arrays_sha256"]
    with np.load(path, allow_pickle=False) as arrays:
        patches = arrays["patches"]
    codes, exponents = pixel_codes(patches)
    n, c, _, _ = patches.shape
    active = np.any(codes.reshape(n, -1, 128, 6, 6) != 0, axis=2)
    tags = np.where(active, exponents, ZERO).astype(np.int16)
    record = op["zero_header_source"]
    assert record["codes"] == array_identity(codes)
    assert record["semantic_exponents"] == array_identity(exponents)
    assert record["tagged_metadata"] == array_identity(tags)
    assert record["empty_source_cells"] == int((~active).sum())
    assert record["total_source_cells"] == tags.size
    assert (
        record["metadata_payload_bytes"]
        == record["old_declared_i16_payload_bytes"]
        == 2 * tags.size
    )
    assert op["partials"] == old["partials"] and op["panels"] == old["panels"]
    assert (
        op["output_identity"] == old["output_identity"]
        and op["metrics"] == old["metrics"]
    )
    for key, value in old["work"].items():
        assert op["work"][key] == (
            0 if key == "source_header_values_examined" else value
        )
    checks = []
    for first in range(0, c, 256):
        k = min(256, c - first)
        padded = (k + 127) // 128 * 128
        block = codes[:, first : first + padded]
        exponent = exponents[:, first // 128 : (first + padded) // 128]
        tag = tags[:, first // 128 : (first + padded) // 128]
        gather = lambda a: np.concatenate(
            [a[:, :, y : y + 4, x : x + 4] for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))]
        )
        q, e, t = gather(block), gather(exponent), gather(tag)
        expected = expected_common(q, e)
        # Call only the actual metadata-only function; it receives no codes.
        actual = candidate_headers(t, channels=k)
        np.testing.assert_array_equal(actual.common_exponents, expected)
        assert actual.source_values_examined == 0
        assert actual.source_scale_cells_examined == t.size
        naive = np.maximum(e.min((1, 2, 3)), e.max((1, 2, 3)) - 6)
        checks.append(
            dict(
                first_channel=first,
                windows=len(q),
                common_exponents=array_identity(expected),
                naive_metadata_only_different=int((naive != expected).sum()),
                largest_naive_step_increase_bits=int((naive - expected).max(initial=0)),
                tagged_metadata_cells=t.size,
            )
        )
    return dict(
        capture=op["capture"],
        layer=op["layer"],
        empty_cells=int((~active).sum()),
        cells=tags.size,
        groups=checks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "audit_producer_zero_headers.py",
            "producer_exact_audit.py",
            "producer_zero_headers.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and source["full_48_operator_coverage"]
    assert (
        source["settings"]["zero_aware_headers"] and not source["experiments"]["dirty"]
    )
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha
    previous = ROOT / source["reference_composition"]
    assert digest(previous) == source["reference_composition_sha256"]
    old = json.loads(previous.read_text())
    assert old["status"] == "complete" and old["full_48_operator_coverage"]
    assert len(source["operators"]) == len(old["operators"]) == 48
    cases = []
    for new, before in zip(source["operators"], old["operators"], strict=True):
        assert (new["capture"], new["layer"], new["source_arrays_sha256"]) == (
            before["capture"],
            before["layer"],
            before["source_arrays_sha256"],
        )
        cases.append(audit_operator(new, before))
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=cases,
        summary=dict(
            empty_cells=sum(o["empty_cells"] for o in cases),
            cells=sum(o["cells"] for o in cases),
            common_headers=sum(g["windows"] for o in cases for g in o["groups"]),
            different_untagged_common_headers=sum(
                g["naive_metadata_only_different"] for o in cases for g in o["groups"]
            ),
            removed_deployed_header_code_scans=sum(
                o["work"]["source_header_values_examined"] for o in old["operators"]
            ),
            remaining_header_metadata_cells=sum(
                o["work"]["source_header_scale_cells_examined"]
                for o in source["operators"]
            ),
        ),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=[
            "Expected codes/exponents use the existing independent source oracle; active/common grids use direct source-code loops. Candidate metadata function is invoked as the system under test, not as expected-output logic. Downstream reported identities/counts are compared with the matched old report; products are not independently replayed here.",
            "Frozen48 operator sources, not new model inputs, final-network quality, physical header transport, bank throughput or energy.",
        ]
    )
    save_report(output / "report.json", report)
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
