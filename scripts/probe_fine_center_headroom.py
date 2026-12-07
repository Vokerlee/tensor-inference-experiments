"""Bound additional sparse-fine admissions on the same saved source cohorts.

Evaluate an offline complete center oracle only as an upper-bound screen.
No layer thresholds are fitted, no network/receiver decision uses a matrix
product, and no new hardware implementation or physical benefit is claimed.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from affine_shared_refinement import prepare as shared_prepare
from array_evidence_audit import array_identity, digest
from endpoint_affine_refinement import prepare
from experiment_evidence import save_report, source_provenance
from fine_center_oracle import admit
from probe_compact_shared_queries import SOURCES as PREVIOUS_SOURCES
from probe_shared_affine_portability import cohorts

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys((Path(__file__).name, "fine_center_oracle.py", *PREVIOUS_SOURCES))
)


def observe(values):
    source = shared_prepare(values)
    current = prepare(values, endpoint_provider="header", extra_coarse_center=True)
    oracle = admit(source.fine.codes)
    added = source.selection.gain_eligible & ~current.refined & oracle.admissible
    old_codes = current.full_codes()
    codes = np.where(added[..., None], source.fine.codes, old_codes)
    steps = np.where(added, source.fine.steps, current.steps)
    old_error = np.square(
        old_codes.astype(np.float64) * current.steps[..., None] - values
    ).sum(axis=-1)
    error = np.square(codes.astype(np.float64) * steps[..., None] - values).sum(axis=-1)
    assert np.all(
        error <= old_error + np.finfo(np.float64).eps * np.maximum(1, old_error)
    )
    return dict(
        source_identity=array_identity(values),
        source_rows=int(steps.size),
        current_fine_rows=int(current.refined.sum()),
        oracle_extra_fine_rows=int(added.sum()),
        current_sum_squared_error=float(old_error.sum()),
        oracle_sum_squared_error=float(error.sum()),
        extra_sparse_entries=int(oracle.degrees[added].sum()),
        extra_nonzero_center_rows=int(np.count_nonzero(oracle.centers[added])),
        previously_zero_center_extra_rows=int(
            np.count_nonzero(added & (current.centers == 0))
        ),
        extra_degree_histogram=np.bincount(oracle.degrees[added], minlength=5).tolist(),
        selected_center_identity=array_identity(oracle.centers),
        degree_identity=array_identity(oracle.degrees),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and len(source["entries"]) == 336
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for entry in source["entries"]:
        groups = [observe(v) for v in cohorts(entry)]
        entries.append(dict(family=entry["family"], groups=groups))
        if len(entries) % 24 == 0:
            print(json.dumps(dict(entries=len(entries))), flush=True)
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        entries=entries,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=[
            "Offline sorting and fifteen extreme-pair interval checks bound all degree4 recodings with ternary HIGH and bounded centers; their cost is not charged as implementable hardware.",
            "Only the same frozen source values are used. Existing admissions stay fixed; extra admissions are not evaluated through receiving weights or a changed neural trajectory.",
            "Source SSE improvement is not task quality, energy, or a recommendation to implement a top-five observer.",
        ],
    )
    save_report(output / "report.json", report)
    print(json.dumps(dict(status="complete", entries=len(entries))))


if __name__ == "__main__":
    main()
