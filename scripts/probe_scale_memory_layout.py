"""Probe isolated code/scale writer and preloaded reader contracts; no models."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from scale_memory_layout import Format, Writer, read_pair, write_cells


ROOT = Path(__file__).resolve().parents[1]


def store(path, payload):
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))
    return dict(path=str(path.relative_to(ROOT)), sha256=digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feeder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "scale_memory_layout.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent = json.loads(gzip.decompress(args.feeder.read_bytes()))
    assert parent["status"] == "complete"
    derived = sorted(
        {
            row["geometry"]["height"]
            * row["geometry"]["width"]
            * ((row["geometry"]["channels"] + 127) // 128)
            for row in parent["cases"]
        }
    )
    cell_counts = sorted(set(derived) | {1, 3, 65, 129, 257})
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        feeder=str(args.feeder.resolve().relative_to(ROOT)),
        feeder_sha256=digest(args.feeder),
        derived_cells=derived,
        cell_counts=cell_counts,
        writers=[],
        read_summaries=[],
        limitations=[
            "Proposed128-channel cell ordering; not confirmed target ingress or a new numerical quantizer.",
            "Word tags/addresses only: no source values, matrix arithmetic or final-network quality.",
            "Prepared cells, independent banks and aggregate word buses are declared assumptions; quantization and routing costs are outside scope.",
            "Writes and preloaded reads run separately; no concurrent1RW pipeline, rolling overwrite or target-clock/energy inference.",
            "Cached scales are a diagnostic precondition with lookup/prefetch cost unpaid; cold reads include every scale word.",
            "Swizzle alignment/tail padding is charged, but circuitry and source-layout conversion are unpriced.",
            "Reader reassembly and complete matrix/weight/result lifetimes remain outside the experiment.",
        ],
    )
    for cells in cell_counts:
        for layout, policy in (
            ("inline", "immediate"),
            ("planar", "immediate"),
            ("planar", "deferred"),
            ("swizzled", "immediate"),
        ):
            for bus in (65, 66, 128):
                for period in (1, 3):
                    format = Format(cells, layout)
                    contract = Writer(bus, period, 2, policy)
                    result = write_cells(format, contract)
                    index = len(report["writers"])
                    witness = store(output / f"write{index:03d}.json.gz", result)
                    report["writers"].append(
                        dict(
                            format=asdict(format),
                            contract=asdict(contract),
                            result={k: v for k, v in result.items() if k != "trace"},
                            witness=witness,
                        )
                    )
        save_report(output / "report.json", report)
        print(
            f"cells={cells}: {len(report['writers'])} writer cases complete", flush=True
        )
    reads = []
    for cells in cell_counts:
        for layout in ("inline", "planar", "swizzled"):
            format = Format(cells, layout)
            for cached in (False, True):
                rows = [
                    read_pair(format, first, cached_scales=cached)
                    for first in range(0, cells, 2)
                ]
                reads.extend(dict(format=asdict(format), result=row) for row in rows)
                report["read_summaries"].append(
                    dict(
                        format=asdict(format),
                        cached_scales=cached,
                        packets=len(rows),
                        phases=sum(r["phases"] for r in rows),
                        reads=sum(r["reads"] for r in rows),
                        nonminimal=sum(
                            r["phases"] != r["simple_lower_bound"] for r in rows
                        ),
                    )
                )
    report["reads"] = store(output / "reads.json.gz", reads)
    report["read_cases"] = len(reads)
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)
    print(
        json.dumps({k: report[k] for k in ("status", "read_cases", "maximum_rss_kib")})
    )


if __name__ == "__main__":
    main()
