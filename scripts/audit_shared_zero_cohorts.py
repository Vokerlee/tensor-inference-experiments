"""Independently replay saved masks, RNE codes and integer receiver products.

No producer quantizer, cohort census or floating BLAS dot oracle is imported.
This verifies numerical/count evidence, not a physical gather implementation.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, scalar_metrics
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def rne(values):
    lower = np.floor(values)
    fraction = values - lower
    increment = (fraction > 0.5) | ((fraction == 0.5) & (lower % 2 == 1))
    return lower + increment


def load_arrays(report):
    path = (ROOT / report["arrays"]).resolve()
    path.relative_to(ROOT)
    if digest(path) != report["arrays_sha256"]:
        raise ValueError("retained array digest changed")
    return np.load(path, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "baseline", "evidence", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py"),
    )
    capture = json.loads(args.capture.read_text())
    baseline = json.loads(args.baseline.read_text())
    evidence = json.loads(args.evidence.read_text())
    if any(row["status"] != "complete" for row in (capture, baseline, evidence)):
        raise ValueError("complete parent evidence required")
    if evidence["capture_report_sha256"] != digest(args.capture) or evidence[
        "baseline_report_sha256"
    ] != digest(args.baseline):
        raise ValueError("parent report digest changed")
    with load_arrays(capture["calls"][0]) as data:
        source = data["source"].astype(np.float64)
        weight = data["weight_kn"].astype(np.float64)
        native, bias = data["native_output"], data["bias"]
    with load_arrays(baseline) as data:
        qw, old_codes = data["qw"].astype(np.int64), data["qa"]
        old_exponents, old_reference = data["exponents"][..., 0], data["reference"]
    old_maximum = np.max(np.abs(source.reshape(len(source), -1, 256)), axis=-1)
    fraction, old_ea = np.frexp(old_maximum / 127)
    old_ea -= fraction == 0.5
    old_ea = np.where(old_maximum > 0, old_ea, 0)
    ew = old_exponents - old_ea
    assert np.all(ew == ew[:1])
    grid = evidence.get("settings", {}).get("source_group", 256)
    unified = grid != 256
    maximum = np.max(np.abs(source.reshape(len(source), -1, grid)), axis=-1)
    if unified:
        assert grid == source.shape[1]
        weight_step = np.exp2(np.ceil(np.log2(np.max(np.abs(weight)) / 127)))
        assert np.max(np.abs(weight)) <= 127 * weight_step
        assert np.max(np.abs(weight)) > 127 * weight_step / 2
        qw = rne(weight / weight_step).astype(np.int64)
        ew = np.full_like(old_exponents, int(np.log2(weight_step)))
    checked_cohorts = checked_codes = checked_outputs = 0
    with load_arrays(evidence) as data:
        for record in evidence["records"]:
            bits = record["bits"]
            codes, exponents, output = (
                data[f"{key}{bits}"] for key in ("codes", "exponents", "output")
            )
            limit = (1 << (bits - 1)) - 1
            steps = np.exp2(np.ceil(np.log2(np.where(maximum > 0, maximum / limit, 1))))
            assert np.all(maximum <= limit * steps)
            assert np.all((maximum == 0) | (maximum > limit * steps / 2))
            scaled = source.reshape(len(source), -1, grid) / steps[..., None]
            independent_codes = rne(scaled).astype(np.int8).reshape(source.shape)
            np.testing.assert_array_equal(independent_codes, codes)
            np.testing.assert_array_equal(
                np.repeat(np.log2(steps).astype(np.int16), grid // 256, axis=1) + ew,
                exponents,
            )
            if bits == 8 and not unified:
                assert old_codes.tobytes() == codes.tobytes()
                assert old_reference.tobytes() == output.tobytes()
            else:
                independent_output = np.zeros_like(output)
                for group, start in enumerate(range(0, source.shape[1], 256)):
                    integer_dot = (
                        codes[:, start : start + 256].astype(np.int64)
                        @ qw[start : start + 256]
                    )
                    independent_output += np.ldexp(
                        integer_dot.astype(np.float32), exponents[:, group, None]
                    )
                independent_output += bias
                assert independent_output.tobytes() == output.tobytes()
            assert scalar_metrics(output, native) == record["local_vs_native"]
            checked_codes += codes.size
            checked_outputs += output.size
            for schedule in record["schedules"]:
                size = schedule["cohort_rows"]
                assert len(schedule["cohorts"]) == (len(codes) + size - 1) // size
                accumulated = dict.fromkeys(schedule["totals"], 0)
                zeros = 0
                compatible_rows = 0
                for index, row in enumerate(schedule["cohorts"]):
                    start = index * size
                    part = codes[start : start + size]
                    scale = exponents[start : start + size]
                    active = (
                        (np.count_nonzero(part, axis=0) > 0)
                        .reshape(-1, 256)
                        .sum(axis=1)
                    )
                    assert row["start"] == start and row["rows"] == len(part)
                    assert row["active_k_by_group"] == active.tolist()
                    compatible = all(len(set(vector.tolist())) == 1 for vector in scale)
                    assert row["cross_group_scale_compatible"] == compatible
                    compatible_rows += len(part) if compatible else 0
                    skipped = len(part) * (codes.shape[1] - int(active.sum()))
                    assert row["common_zero_slots"] == skipped
                    zeros += skipped
                    optimistic = (int(active.sum()) + 255) // 256
                    group_blocks = sum(value > 0 for value in active)
                    counts = dict(
                        baseline=len(active),
                        within_group=group_blocks,
                        scale_compatible=optimistic if compatible else group_blocks,
                        optimistic=optimistic,
                    )
                    for mode, blocks in counts.items():
                        assert row[mode + "_blocks"] == blocks
                        accumulated[mode + "_weight_configurations"] += blocks
                        accumulated[mode + "_row_blocks"] += len(part) * blocks
                    checked_cohorts += 1
                assert accumulated == schedule["totals"]
                assert compatible_rows == schedule["scale_compatible_rows"]
                assert zeros / codes.size == schedule["common_zero_fraction"]
                assert (
                    np.count_nonzero(codes == 0) / codes.size
                    == schedule["scalar_zero_fraction"]
                )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            evidence_report_sha256=digest(args.evidence),
            checked_codes=checked_codes,
            checked_outputs=checked_outputs,
            checked_cohorts=checked_cohorts,
            limitations=[
                "A8 products reuse the independently audited parent baseline; A4/A6 use fresh INT64 dot products",
                "Numerical/count audit, not packed memory, controller area, cycles, energy or full-model quality",
            ],
        ),
    )
    print(
        checked_codes,
        "codes,",
        checked_outputs,
        "outputs,",
        checked_cohorts,
        "cohorts independently checked",
        flush=True,
    )


if __name__ == "__main__":
    main()
