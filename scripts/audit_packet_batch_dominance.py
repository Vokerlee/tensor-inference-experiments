"""Check a stronger weight-stationary counterexample to all-K batch reuse.

This compares declared storage/traffic schedules, not bank-feasible hardware
timings. In this SANA scope, all M partials for one N128 panel fit RESULT.
Thus one K256/N128 weight bank can serve every M128 block before replacement.
With the same source format and N-panel order, source replay is unchanged and
each weight bank loads once. A reduction versus M-batched weight reloads is
therefore not a global memory-schedule advantage.
"""

import argparse
from math import ceil
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import complete_report, save_report, source_provenance


def footprint(m):
    if type(m) is not int or m < 1:
        raise ValueError("positive M required")
    # Conservative common bound for every preserved unsigned9 codec: signed
    # LOW256 + ternary bitmap64 + header8, or packed9+header6. Also bounds
    # split-header layouts. Context and each row individually aligned256.
    argument = 256 + min(m, 128) * 512 + 32768 + 1024
    result = m * 128 * 4 + 2 * min(m, 128) * 128 * 4
    side = 8 + min(m, 128) * 8 + 1024
    return dict(argument_bytes=argument, result_bytes=result, side_bytes=side)


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--batches", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    source = source_provenance(
        root, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    full, batches = complete_report(a.full), complete_report(a.batches)
    assert digest(a.full / "report.json") == batches["parent_sha256"]
    calls = next(v for v in full["variants"] if v["mode"] == "a9")["calls"]
    assert len(calls) == batches["matrices"] == 56
    cold_weight_bytes, peaks = 0, dict(argument_bytes=0, result_bytes=0, side_bytes=0)
    for call in calls:
        m, k = call["input_shape"]
        assert (m, k, call["output_shape"][1]) == (1024, 2880, 1152)
        for key, value in footprint(m).items():
            peaks[key] = max(peaks[key], value)
        cold_weight_bytes += ceil(k / 256) * ceil(call["output_shape"][1] / 128) * 32768
    assert peaks["argument_bytes"] <= 1 << 20
    assert peaks["result_bytes"] <= 4 << 20
    assert peaks["side_bytes"] <= 256 << 10
    comparable, raw_savings, strict = 0, 0, 0
    for name, controls in batches["configurations"].items():
        for label, totals in controls.items():
            if totals["feasible_matrices"] != 56:
                continue
            assert totals["weight_payload_bytes"] >= cold_weight_bytes
            assert totals["reloads"] >= 56
            comparable += 1
            strict += totals["weight_payload_bytes"] > cold_weight_bytes
        if name in batches["frontiers"]:
            raw_savings += (
                batches["frontiers"][name]["reduction_weight_reload_payload"] > 0
            )
    a.output.resolve().relative_to(root / "results")
    a.output.parent.mkdir(parents=True, exist_ok=False)
    save_report(
        a.output,
        dict(
            status="complete",
            **source,
            scope=__doc__,
            parents={
                name: digest(getattr(a, name) / "report.json")
                for name in ("full", "batches")
            },
            matrices=56,
            conservative_peak_reservations=peaks,
            weight_stationary_cold_weight_payload_bytes=cold_weight_bytes,
            comparable_format_configurations=comparable,
            strictly_more_weight_load_payload=strict,
            capacity_frontiers_with_apparent_batch_advantage=raw_savings,
            all_comparable_batch_cases_weakly_dominated_in_source_replay_and_weight_reload_counts=True,
            limitations=[
                "Same current packet format, producer placement and N-panel order on both schedules. Source/metadata replay is equal; only bank load count is compared.",
                "Larger N tiles may further reduce source replay. No global optimum, energy or physical bank/port feasibility claim.",
                "The result depends on all M partials fitting RESULT. Larger-M networks or smaller RESULT require a new blocked comparison; do not generalize this proof.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
