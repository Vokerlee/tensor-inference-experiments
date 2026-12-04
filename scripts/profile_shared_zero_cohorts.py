"""Probe actual complete ConvNeXtV2 receiver rows using existing native evidence.

No modified network or new model run. Local receiver errors include quantized
weights and declared grouped arithmetic, not activation quantization alone.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, scalar_metrics
from experiment_evidence import save_report, source_provenance
from projection_probe_data import fixed_weight
from shared_zero_cohorts import census, quantize


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unified-range", action="store_true")
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "shared_zero_cohorts.py",
            "projection_probe_data.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(args.capture.read_text())
    baseline = json.loads(args.baseline.read_text())
    if (
        parent["status"] != "complete"
        or not parent["native_repeat_matches_bytes"]
        or baseline["status"] != "complete"
        or len(parent["calls"]) != 1
    ):
        raise ValueError("complete native and arithmetic evidence required")
    record = parent["calls"][0]
    path = (ROOT / record["arrays"]).resolve()
    path.relative_to(ROOT)
    if digest(path) != record["arrays_sha256"]:
        raise ValueError("native capture changed")
    with np.load(path, allow_pickle=False) as data:
        source, weight = data["source"], data["weight_kn"]
        native, bias = data["native_output"], data["bias"]
    path = (ROOT / baseline["arrays"]).resolve()
    path.relative_to(ROOT)
    if digest(path) != baseline["arrays_sha256"]:
        raise ValueError("arithmetic baseline changed")
    with np.load(path, allow_pickle=False) as data:
        old_codes, old_reference = data["qa"], data["reference"]
    m, k = source.shape
    if weight.shape != (k, 128):
        raise ValueError("one valid N128 receiver panel required")
    grid = k if args.unified_range else 256
    prepared, ew = fixed_weight(weight, group=grid)
    ew = np.repeat(ew, grid // 256, axis=0)
    qw_full = np.rint(prepared / np.repeat(np.exp2(ew), 256, axis=0))
    if args.unified_range and k * 127**2 >= 2**24:
        raise ValueError("unified exact integer FP32 replay needs a bounded K")
    records, retained = [], {}
    for bits in (8, 6, 4):
        codes, ea = quantize(source, bits, reduction=grid)
        ea = np.repeat(ea, grid // 256, axis=1)
        exponents = ea + ew[:, 0]
        output = np.zeros((m, 128), np.float32)
        for group, start in enumerate(range(0, k, 256)):
            step = np.ldexp(1.0, int(ew[group, 0]))
            qw = np.rint(prepared[start : start + 256] / step)
            dot = codes[:, start : start + 256].astype(np.float64) @ qw
            if not np.array_equal(dot, dot.astype(np.int32)):
                raise ValueError("integer oracle failed")
            output += np.ldexp(dot.astype(np.float32), exponents[:, group, None])
        output += bias
        if (
            bits == 8
            and not args.unified_range
            and (
                codes.tobytes() != old_codes.tobytes()
                or output.tobytes() != old_reference.tobytes()
            )
        ):
            raise ValueError("A8 baseline changed")
        retained[f"codes{bits}"] = codes
        retained[f"exponents{bits}"] = exponents
        retained[f"output{bits}"] = output
        rows = [
            census(codes, exponents, size) for size in (1, 4, 16, 32, 128, 512, 4096, m)
        ]
        if args.unified_range:
            for schedule in rows:
                if schedule["cohort_rows"] not in (16, 128):
                    continue
                replay = np.zeros_like(output)
                for cohort in schedule["cohorts"]:
                    start = cohort["start"]
                    end = start + cohort["rows"]
                    active = np.flatnonzero(np.any(codes[start:end] != 0, axis=0))
                    for left in range(0, len(active), 256):
                        columns = active[left : left + 256]
                        dot = (
                            codes[start:end][:, columns].astype(np.float64)
                            @ qw_full[columns]
                        )
                        replay[start:end] += np.ldexp(
                            dot.astype(np.float32), exponents[start:end, :1]
                        )
                replay += bias
                if replay.tobytes() != output.tobytes():
                    raise ValueError("unified common-mask packed replay changed output")
                schedule["packed_replay_matches_bytes"] = True
        records.append(
            dict(
                bits=bits,
                local_vs_native=scalar_metrics(output, native),
                schedules=rows,
            )
        )
        print(
            bits,
            "zeros",
            rows[0]["scalar_zero_fraction"],
            "M128",
            rows[4]["totals"],
            flush=True,
        )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "cohorts.npz"
    np.savez_compressed(path, **retained)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            settings=dict(source_group=grid, weight_group=grid, physical_reduction=256),
            capture_report_sha256=digest(args.capture),
            baseline_report_sha256=digest(args.baseline),
            arrays=str(path.relative_to(ROOT)),
            arrays_sha256=digest(path),
            records=records,
            limitations=[
                "One reused image, all 9216 actual rows and one valid N128 panel, not full task quality",
                "A4/A6 use INT8 dot products, not a native low-bit multiplier throughput claim",
                "Counts describe a hypothetical common-mask gather/packed-weight path, not unmodified hardware",
                "No cross-group packing unless every cohort row has equal total scale exponents across all groups",
                "Optimistic counts ignore scale constraints and are an unattainable comparison in general",
                "Cross-group FP32 reassociation is not replayed; scale compatibility alone does not certify prefix bytes",
                "Buffered code bytes exclude incoming FP32, observer state, scale storage, gathered weights and staging",
                "Selection, read/gather, packing, weight programming, metadata and cohort latency remain extra costs",
                "Weight configurations assume no cross-cohort retained weights, not a backing-memory fetch inventory",
                "Row-block counts exclude padded M slots, pipeline startup, drain, output transfer and energy coefficients",
                "No novelty claim: common-mask compaction and receiver geometry were already investigated",
            ],
        ),
    )


if __name__ == "__main__":
    main()
