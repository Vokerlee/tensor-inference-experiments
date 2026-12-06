"""Screen bounded exact-pattern reuse using audited, saved A9 carry packets."""

import argparse
from itertools import product
import json
from pathlib import Path
import resource
import time

import numpy as np

from array_evidence_audit import digest
from carry_pattern_cache import row_order, simulate
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def configurations():
    for threshold, order, cohort, replacement in product(
        (4, 8), ("subtile-major", "window-major"), (16, 64), ("lru", "fifo")
    ):
        for kind, lines in (
            ("result", 0),
            ("result", 1),
            ("result", 4),
            ("result", 16),
            ("weight-row", 4),
            ("weight-row", 16),
            ("weight-row", 64),
        ):
            yield dict(
                threshold=threshold,
                order=order,
                cohort=cohort,
                replacement=replacement,
                kind=kind,
                lines=lines,
            )


def patterns_from_packets(data, prefix):
    degree = data[prefix + "high_degree"]
    rows = data[prefix + "sparse_rows"]
    offsets = data[prefix + "sparse_offsets"]
    indices = data[prefix + "sparse_indices"]
    values = data[prefix + "sparse_values"]
    patterns = [None] * degree.size
    for i, row in enumerate(rows):
        first, last = int(offsets[i]), int(offsets[i + 1])
        patterns[int(row)] = tuple(
            (int(k), int(v))
            for k, v in zip(indices[first:last], values[first:last], strict=True)
        )
        assert len(patterns[int(row)]) == int(degree.ravel()[row])
    return degree.shape, patterns


def measure(record, data):
    fine = next(c for c in record["cases"] if c["name"] == "a9")
    prepared = [
        patterns_from_packets(data, f"a9_g{g}_") for g in range(len(fine["groups"]))
    ]
    results = []
    for config in configurations():
        counters = {}
        for (shape, patterns), group in zip(prepared, fine["groups"], strict=True):
            planes, rows = shape
            order = row_order(rows, config["order"])
            group_counts = {}
            for plane in range(planes):
                stream = [patterns[plane * rows + m] for m in order]
                stream = [
                    p if p is not None and len(p) <= config["threshold"] else None
                    for p in stream
                ]
                counts = simulate(
                    stream,
                    cohort=config["cohort"],
                    lines=config["lines"],
                    replacement=config["replacement"],
                    kind=config["kind"],
                )
                for key, value in counts.items():
                    if key in ("state_bytes", "maximum_live_lines"):
                        group_counts[key] = max(group_counts.get(key, 0), value)
                    else:
                        group_counts[key] = group_counts.get(key, 0) + value
            panels = record["output_panels"]
            route = next(
                r for r in group["routes"] if r["threshold"] == config["threshold"]
            )
            assert (
                group_counts["correction_rows"] * panels
                == route["eligible_high_vectors"]
            )
            assert (
                group_counts["baseline_vector_steps"] * panels
                == route["padded_vector_steps"]
            )
            for key, value in group_counts.items():
                if key in ("state_bytes", "maximum_live_lines"):
                    counters[key] = max(counters.get(key, 0), value)
                else:
                    counters[key] = counters.get(key, 0) + panels * value
        results.append(dict(configuration=config, counters=counters))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "carry_pattern_cache.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    coverage = json.loads(args.coverage.read_text())
    audit = json.loads(args.audit.read_text())
    assert coverage["status"] == audit["status"] == "complete"
    assert audit["coverage_report_sha256"] == digest(args.coverage)
    assert len(coverage["operators"]) == len(audit["operators"]) == 48
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        coverage_report=str(args.coverage.resolve().relative_to(ROOT)),
        coverage_report_sha256=digest(args.coverage),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        operators=[],
        limitations=[
            "Saved sampled windows, not the complete image raster or whole-network quality.",
            "Exact-pattern memoization is established methodology; no novelty or target energy claim.",
            "Contexts are cold per plane/K/N128/cohort; no reuse across weight banks, layers or inputs.",
            "Weights assumed aligned padded K-major N128 rows. Logical bank reads are not physical SRAM energy.",
            "Result fills/readbacks cost 512B; weight-row fills/readbacks 128B. Tags, comparisons and maximum live state are retained separately.",
            "No near-pattern matching, offline references, speculative dot products, metadata-only admission or uncharged warm cache.",
            "One cache is reused sequentially across contexts; parallel contexts require replicated state or a different schedule.",
        ],
    )
    for i, (record, gate) in enumerate(
        zip(coverage["operators"], audit["operators"], strict=True)
    ):
        assert (record["capture"], record["layer"]) == (
            gate["capture"],
            gate["layer"],
        ) and gate["passed"]
        path = ROOT / record["arrays"]
        assert digest(path) == record["arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            results = measure(record, data)
        report["operators"].append(
            dict(
                capture=record["capture"],
                layer=record["layer"],
                source_arrays=record["arrays"],
                source_arrays_sha256=record["arrays_sha256"],
                cases=results,
            )
        )
        if (i + 1) % 12 == 0:
            save_report(output / "report.json", report)
        print(json.dumps(dict(operator=i, complete=True)), flush=True)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
