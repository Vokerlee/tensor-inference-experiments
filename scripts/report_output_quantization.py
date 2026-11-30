#!/usr/bin/env python3
"""Independently audit preserved POT codes and causal event traces with NumPy."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from archive_selective_reference_evidence import attachment_paths, verify_all
from report_winograd import audit_fields, scalar_metrics, write_table


def baseline_events(count: int, timing: dict) -> tuple[int, int, int]:
    """Replay the ordinary max-then-encode FIFO without prediction state."""
    outstanding = []
    now = stalled = peak = 0
    last = -timing["retire_interval"]
    for _ in range(count):
        outstanding = [done for done in outstanding if done > now]
        if len(outstanding) >= timing["raw_capacity"]:
            delay = outstanding[0] - now
            now += delay
            stalled += delay
            outstanding = [done for done in outstanding if done > now]
        last = max(now + timing["max_latency"] + timing["encode_latency"],
                   last + timing["retire_interval"])
        outstanding.append(last)
        peak = max(peak, len(outstanding))
        now += timing["cadence"]
    return last, stalled, peak


def audit(report: dict, arrays: dict) -> list[dict]:
    partials = arrays["partials"]
    vectors = partials.reshape(-1, partials.shape[-1]).astype(np.float64)
    maximum = np.abs(vectors).max(-1)
    exponents = np.frexp(maximum)[1] - 7
    exponents += maximum > np.ldexp(np.full(len(maximum), 127.), exponents)
    exponents[maximum == 0] = 0
    if not np.array_equal(exponents, arrays["exponents"]):
        raise ValueError("recorded canonical bins changed")
    codes = np.rint(vectors / np.ldexp(np.ones(len(maximum)), exponents)[:, None]).clip(-127, 127)
    if not np.array_equal(codes, arrays["encoded"]):
        raise ValueError("recorded codes changed")
    restored = np.ldexp(codes.astype(np.float32), exponents[:, None]).reshape(partials.shape)
    if not np.array_equal(restored.sum(1), arrays["compressed_output"]):
        raise ValueError("compressed output disagrees with codes")
    if not np.array_equal(partials.sum(1), arrays["operand_output"]):
        raise ValueError("operand output disagrees with partials")
    audit_fields(scalar_metrics(arrays["compressed_output"], arrays["operand_output"]),
                 report["compressed_vs_operand"])
    audit_fields(scalar_metrics(arrays["operand_output"], arrays["original_output"]),
                 report["operand_vs_original"])
    summaries = []
    for case in report["cases"]:
        timing = case["timing"]
        records = case["records"]
        if len(records) != len(vectors):
            raise ValueError("missing vector events")
        pending, state = [], {}
        cursor = 0
        stalled = misses = peak = 0
        arrival = next_replay = 0
        last_retire = -timing["retire_interval"]
        for index, row in enumerate(records):
            if len(pending) - cursor >= timing["raw_capacity"]:
                arrival = max(arrival, pending[cursor]["retire"])
            stalled = arrival - index * timing["cadence"]
            while cursor < len(pending) and pending[cursor]["retire"] <= arrival:
                retired = pending[cursor]
                state[retired["stream"]] = retired["actual"]
                cursor += 1
            predicted = state.get(row["stream"], 0)
            actual = int(exponents[index])
            hit = predicted == actual
            if (row["index"] != index or row["arrival"] != arrival or row["predicted"] != predicted
                    or row["actual"] != actual or row["hit"] != hit):
                raise ValueError("noncausal predictor or inconsistent bin event")
            if hit:
                ready = arrival + max(timing["guard_latency"], timing["encode_latency"])
            else:
                misses += 1
                start = max(arrival + timing["guard_latency"], next_replay)
                next_replay = start + timing["replay_interval"]
                ready = start + timing["max_latency"] + timing["encode_latency"]
            last_retire = max(ready, last_retire + timing["retire_interval"])
            if row["retire"] != last_retire:
                raise ValueError("replay/retirement event changed")
            pending.append(row)
            peak = max(peak, len(pending) - cursor)
            arrival += timing["cadence"]
        if (stalled != case["stall_cycles"] or misses != case["misses"]
                or peak != case["peak_raw_vectors"] or last_retire != case["last_retirement_cycle"]):
            raise ValueError("summary disagrees with event trace")
        expected_baseline = baseline_events(len(records), timing)
        recorded_baseline = tuple(case[key] for key in (
            "baseline_last_retirement_cycle", "baseline_stall_cycles", "baseline_peak_raw_vectors"))
        if expected_baseline != recorded_baseline:
            raise ValueError("baseline event summary changed")
        summaries.append({**timing, "vectors": len(records), "hits": len(records) - misses,
                          "hit_fraction": 1 - misses / len(records), "stall_cycles": stalled,
                          "last_retirement_cycle": last_retire, "peak_raw_vectors": peak,
                          "baseline_last_retirement_cycle": case["baseline_last_retirement_cycle"],
                          "baseline_stall_cycles": case["baseline_stall_cycles"],
                          "baseline_peak_raw_vectors": case["baseline_peak_raw_vectors"],
                          "quantizer_vector_passes": len(records) + misses,
                          "max_reduction_vectors": misses})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_all(args.archive)
    index = json.loads((args.archive / "index.json").read_text())
    if len(index["files"]) != 1:
        raise ValueError("one output-quantization report required")
    report = json.loads(gzip.decompress((args.archive / index["files"][0]["archive"]).read_bytes()))
    if report["status"] != "complete" or report["experiments"]["dirty"]:
        raise ValueError("complete clean-source report required")
    path = attachment_paths(args.archive)[report["arrays"].removeprefix("results/")]
    with np.load(path, allow_pickle=False) as arrays:
        rows = audit(report, arrays)
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / "cases.csv", rows)
    (args.output / "validation.json").write_text(json.dumps({
        "cases_audited": len(rows), "vector_events_audited": sum(row["vectors"] for row in rows),
        "canonical_codes_and_reconstructed_outputs_match": True,
        "limitation": "Event replay verifies the stated assumptions, not physical cycle parameters or energy",
    }, indent=2) + "\n")
    print(f"Audited {len(rows)} cases")


if __name__ == "__main__":
    main()
