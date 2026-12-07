"""Direct-query audit of shared-affine portability, without model or products."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_affine_shared_refinement import direct_queries
from experiment_evidence import save_report
from probe_shared_affine_portability import cohorts

ROOT = Path(__file__).resolve().parents[1]


def check(values, group):
    codes, steps, centers, refined, _, _, coarse, coarse_steps, coarse_centers = (
        direct_queries(values)
    )
    target = group["policies"]["shared-affine-half-step-s4"]
    base = group["policies"]["zero-point8"]
    assert array_identity(values) == group["source_identity"]
    for key, value in (("codes", codes), ("steps", steps), ("centers", centers)):
        assert array_identity(value) == target[key], key
    for key, value in (
        ("codes", coarse),
        ("steps", coarse_steps),
        ("centers", coarse_centers),
    ):
        assert array_identity(value) == base[key], key
    high = (codes + 128) // 256
    low = codes - 256 * high
    degree = np.count_nonzero(high, axis=-1)
    for key, value in dict(
        source_low_live_rows=int(np.any(low != 0, axis=-1).sum()),
        source_offset_rows=int(np.count_nonzero(centers)),
        source_sparse_rows=int(np.count_nonzero(degree)),
        source_sparse_entries=int(degree.sum()),
    ).items():
        assert target[key] == value, key
    assert (
        target["high_degree_histogram"]
        == np.bincount(degree.ravel(), minlength=257).tolist()
    )
    assert (
        target["high_magnitude_histogram"]
        == np.bincount(np.abs(high).ravel(), minlength=3).tolist()
    )
    decoded = (codes.astype(np.float64) + centers[..., None]) * steps[..., None]
    error = float(np.square(decoded - values.astype(np.float64)).sum(axis=-1).sum())
    assert target["sum_squared_error"] == error
    stats = group["shared_preparation"]
    assert stats["fp32_source_divisions"] == values.size
    assert stats["integer_query_values"] == 2 * values.size
    assert stats["refined_rows"] == int(refined.sum())
    assert stats["magnitude_two_high_entries"] == int(
        np.count_nonzero(np.abs(high) == 2)
    )
    return dict(
        source_values=values.size,
        source_rows=steps.size,
        refined_rows=int(refined.sum()),
        sparse_entries=int(degree.sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and len(source["entries"]) == 336
    assert not source["experiments"]["dirty"]
    revision = source["experiments"]["commit"]
    for name, sha in source["source_sha256"].items():
        blob = subprocess.check_output(
            ["git", "show", revision + ":scripts/" + name], cwd=ROOT
        )
        assert hashlib.sha256(blob).hexdigest() == sha, name
    assert digest(ROOT / source["source_report"]) == source["source_report_sha256"]
    previous = json.loads((ROOT / source["source_report"]).read_text())
    checked = []
    for entry, old in zip(source["entries"], previous["entries"], strict=True):
        assert entry["source_arrays"] == old["source_arrays"]
        values = cohorts(entry)
        groups = []
        for value, group, prior in zip(
            values, entry["groups"], old["groups"], strict=True
        ):
            assert group["source_identity"] == prior["source_identity"]
            assert (
                group["policies"]["zero-point8"]["sum_squared_error"]
                == prior["ideal_source_errors"]["zero-point8"]["sum_squared_error"]
            )
            groups.append(check(value, group))
        checked.append(dict(family=entry["family"], groups=groups))
    assert "torch" not in sys.modules
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="complete",
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        verified_source_files=len(source["source_sha256"]),
        entries=checked,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=[
            "Direct-query/source-work verification only; no carrier/encoder/selector function or receiving product is called.",
            "The imported transform/capture modules load helpers transitively; this does not execute their quantizers.",
            "Old hybrid and additional format error numbers remain comparison records, not independent receiving or neural-quality audits.",
        ],
    )
    save_report(destination / "report.json", result)
    print(
        json.dumps(
            dict(
                status="complete",
                entries=len(checked),
                groups=sum(len(e["groups"]) for e in checked),
            )
        )
    )


if __name__ == "__main__":
    main()
