"""Audit complete scale-placement campaign coverage and independent word traces."""

import argparse
import gzip
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from scale_memory_layout_audit import audit_reads, audit_writes


ROOT = Path(__file__).resolve().parents[1]


def load(entry):
    path = (ROOT / entry["path"]).resolve()
    path.relative_to(ROOT)
    assert digest(path) == entry["sha256"]
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "scale_memory_layout_audit.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    report = json.loads(args.source.read_text())
    assert report["status"] == "complete"
    parent_path = (ROOT / report["feeder"]).resolve()
    parent_path.relative_to(ROOT)
    assert digest(parent_path) == report["feeder_sha256"]
    parent = json.loads(gzip.decompress(parent_path.read_bytes()))
    assert parent["status"] == "complete"
    derived = sorted(
        {
            r["geometry"]["height"]
            * r["geometry"]["width"]
            * ((r["geometry"]["channels"] + 127) // 128)
            for r in parent["cases"]
        }
    )
    counts = sorted(set(derived) | {1, 3, 65, 129, 257})
    assert report["derived_cells"] == derived and report["cell_counts"] == counts
    expected_writers = {
        (n, layout, policy, bus, period)
        for n in counts
        for layout, policy in (
            ("inline", "immediate"),
            ("planar", "immediate"),
            ("planar", "deferred"),
            ("swizzled", "immediate"),
        )
        for bus in (65, 66, 128)
        for period in (1, 3)
    }
    seen = set()
    phases = writes = 0
    for row in report["writers"]:
        f, c = row["format"], row["contract"]
        key = (
            f["cells"],
            f["layout"],
            c["policy"],
            c["words_per_phase"],
            c["producer_period"],
        )
        assert key in expected_writers and key not in seen and c["ingress_cells"] == 2
        seen.add(key)
        witness = load(row["witness"])
        checked = audit_writes(f, c, witness)
        assert checked == row["result"]
        phases += checked["phases"]
        writes += checked["writes"]
    assert seen == expected_writers
    expected_reads = {
        (n, layout, cached, first)
        for n in counts
        for layout in ("inline", "planar", "swizzled")
        for cached in (False, True)
        for first in range(0, n, 2)
    }
    summaries = {}
    seen = set()
    for row in load(report["reads"]):
        f, r = row["format"], row["result"]
        key = (f["cells"], f["layout"], r["cached_scales"], r["first_cell"])
        assert key in expected_reads and key not in seen and r["words_per_phase"] == 128
        seen.add(key)
        checked = audit_reads(f, r)
        group = key[:3]
        totals = summaries.setdefault(
            group, dict(packets=0, phases=0, reads=0, nonminimal=0)
        )
        totals["packets"] += 1
        totals["phases"] += checked["phases"]
        totals["reads"] += checked["reads"]
        totals["nonminimal"] += checked["phases"] != checked["simple_lower_bound"]
    assert seen == expected_reads and report["read_cases"] == len(seen)
    groups = set()
    for row in report["read_summaries"]:
        f = row["format"]
        key = (f["cells"], f["layout"], row["cached_scales"])
        assert key not in groups
        groups.add(key)
        assert summaries[key] == {
            k: v for k, v in row.items() if k not in ("format", "cached_scales")
        }
    assert groups == set(summaries)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="complete",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        writer_cases=len(expected_writers),
        read_cases=len(expected_reads),
        write_phases_checked=phases,
        writes_checked=writes,
        read_phases_checked=sum(r["phases"] for r in summaries.values()),
        reads_checked=sum(r["reads"] for r in summaries.values()),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope="Independent word/address service and campaign coverage only; no joint read/write pipeline, neural quality, target clocks or energy.",
    )
    save_report(output / "report.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
