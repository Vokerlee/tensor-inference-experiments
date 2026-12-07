"""Independent timestamp-based replay of conditional cold-cache ledgers."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def replay(stream, config):
    lines, cohort = config["lines"], config["cohort"]
    result = config["kind"] == "result"
    size, tag = (128 * config.get("result_bits", 32) // 8, 16) if result else (128, 2)
    counts = dict(
        rows=len(stream),
        correction_rows=0,
        baseline_vector_steps=0,
        remaining_vector_steps=0,
        rhs_read_bytes=0,
        lookups=0,
        hits=0,
        misses=0,
        evictions=0,
        valid_tag_comparisons=0,
        allocated_tag_comparisons=0,
        local_value_read_bytes=0,
        local_value_write_bytes=0,
        maximum_live_lines=0,
        state_bytes=lines * (size + tag),
        cohort_flushes=(len(stream) + cohort - 1) // cohort,
    )
    resident = {}
    clock = 0
    for m, pattern in enumerate(stream):
        if m % cohort == 0:
            resident = {}
        if not pattern or len(pattern) > config["threshold"]:
            continue
        counts["correction_rows"] += 1
        counts["baseline_vector_steps"] += len(pattern)
        if not lines or (
            result and len(pattern) < config.get("minimum_result_degree", 1)
        ):
            counts["remaining_vector_steps"] += len(pattern)
            counts["rhs_read_bytes"] += 128 * len(pattern)
            continue
        if not result:
            counts["remaining_vector_steps"] += len(pattern)
        queries = (pattern,) if result else tuple(k for k, _ in pattern)
        for key in queries:
            clock += 1
            counts["lookups"] += 1
            counts["valid_tag_comparisons"] += len(resident)
            counts["allocated_tag_comparisons"] += lines
            if key in resident:
                counts["hits"] += 1
                counts["local_value_read_bytes"] += size
                if config["replacement"] == "lru":
                    resident[key] = clock
                continue
            counts["misses"] += 1
            if result:
                counts["remaining_vector_steps"] += len(pattern)
            counts["rhs_read_bytes"] += 128 * (len(pattern) if result else 1)
            counts["local_value_write_bytes"] += size
            if len(resident) >= lines:
                oldest = min(resident, key=resident.get)
                del resident[oldest]
                counts["evictions"] += 1
            resident[key] = clock
            counts["maximum_live_lines"] = max(
                counts["maximum_live_lines"], len(resident)
            )
    counts["saved_vector_steps"] = (
        counts["baseline_vector_steps"] - counts["remaining_vector_steps"]
    )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py"),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and len(source["operators"]) == 48
    coverage_path = ROOT / source["coverage_report"]
    assert digest(coverage_path) == source["coverage_report_sha256"]
    coverage = json.loads(coverage_path.read_text())
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    checks = []
    for record, parent in zip(source["operators"], coverage["operators"], strict=True):
        assert (record["capture"], record["layer"]) == (
            parent["capture"],
            parent["layer"],
        )
        path = ROOT / parent["arrays"]
        assert digest(path) == record["source_arrays_sha256"] == parent["arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            streams = {}
            fine = next(c for c in parent["cases"] if c["name"] == "a9")
            for g in range(len(fine["groups"])):
                p = f"a9_g{g}_"
                degrees = data[p + "high_degree"]
                planes, rows = degrees.shape
                packets = {}
                for j, row in enumerate(data[p + "sparse_rows"]):
                    first, last = map(int, data[p + "sparse_offsets"][j : j + 2])
                    packets[int(row)] = tuple(
                        (int(k), int(v))
                        for k, v in zip(
                            data[p + "sparse_indices"][first:last],
                            data[p + "sparse_values"][first:last],
                            strict=True,
                        )
                    )
                for order in ("subtile-major", "window-major"):
                    sequence = np.arange(rows)
                    if order == "window-major":
                        sequence = sequence.reshape(4, -1).T.ravel()
                    for plane in range(planes):
                        streams[g, plane, order] = tuple(
                            packets.get(plane * rows + int(m)) for m in sequence
                        )
            for case in record["cases"]:
                config = case["configuration"]
                totals = {}
                for (g, plane, order), stream in streams.items():
                    if order != config["order"]:
                        continue
                    for key, value in replay(stream, config).items():
                        if key in ("state_bytes", "maximum_live_lines"):
                            totals[key] = max(totals.get(key, 0), value)
                        else:
                            totals[key] = (
                                totals.get(key, 0) + parent["output_panels"] * value
                            )
                assert totals == case["counters"], (record["layer"], config)
        checks.append(
            dict(
                capture=record["capture"],
                layer=record["layer"],
                cases_checked=len(record["cases"]),
                passed=True,
            )
        )
    save_report(
        output / "report.json",
        dict(
            status="complete",
            **provenance,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_report_sha256=digest(args.source),
            operators=checks,
            elapsed_seconds=time.monotonic() - start,
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Replays conditional logical transactions, not physical bank layout, complete-image reuse or device energy."
            ],
        ),
    )
    print(
        json.dumps(
            dict(
                operators=len(checks),
                cases=sum(c["cases_checked"] for c in checks),
                passed=True,
            )
        )
    )


if __name__ == "__main__":
    main()
