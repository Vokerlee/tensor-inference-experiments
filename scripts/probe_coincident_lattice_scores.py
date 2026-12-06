"""Measure exact score activity on the fixed SANA/LTX source captures.

No receiving GEMM, new model trajectory or target-energy experiment is run.
Candidate equality permits scalar operand gating, not free packet compaction.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_lowbit_extension_vision import historical_sources
from coincident_lattice_score import gated_decision
from experiment_evidence import save_report, source_provenance
from integer_microscale_source import POLICY, base_exponents
from lattice_format_selection import decision
from probe_lowbit_extension_vision import disk_guard
from probe_microscale_sources import SOURCES as OLD_SOURCES, source_groups
from quarter_lattice_source import encode, queries


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "coincident_lattice_score.py",
            "quarter_lattice_source.py",
            "lattice_format_selection.py",
            *OLD_SOURCES,
        )
    )
)


def observe(source, parent):
    e = base_exponents(np.max(np.abs(source), axis=-1))
    result = queries(encode(source, e))
    # Bind this query result to the original direct-format parent codes,
    # including its original padded layout rather than only a new local oracle.
    width = source.shape[-1]
    padded = np.pad(
        result.fp4.reshape(-1, width), ((0, 0), (0, (-width) % 256))
    ).reshape(-1, 1, 256)
    assert array_identity(padded) == parent["cases"][POLICY]["identities"]["codes"]
    a, b, r = result.fp4, 8 * result.pot5.astype(np.int16), result.reference8
    selected, delta, margin, stats = gated_decision(r, a, b, certified=False)
    for certified in (False, True):
        expected = decision(r, a, b, certified=certified)
        actual = delta + (margin if certified else 0) < 0
        for left, right in zip((actual, delta, margin), expected, strict=True):
            np.testing.assert_array_equal(left, right)
    return dict(
        shape=list(source.shape),
        source_identity=array_identity(source),
        base_identity=array_identity(e),
        delta_identity=array_identity(delta),
        margin_identity=array_identity(margin),
        proxy_mode_identity=array_identity(selected),
        certified_mode_identity=array_identity(delta + margin < 0),
        statistics=stats,
        all_integer_scores_and_modes_match=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    disk_guard()
    torch.set_num_threads(2)
    parent = json.loads(args.parent.read_text())
    if parent["status"] != "complete" or len(parent["entries"]) != 336:
        raise ValueError("complete fixed336-entry source parent required")
    historical_sources(ROOT, parent)
    provenance = source_provenance(ROOT, SOURCES)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_report_sha256=digest(args.parent),
        entries=[],
        limitations=[
            "Frozen-source score activity, not receiving or whole-model quality, target timing or energy. No new quantization or operand-gating principle is claimed.",
            "Both candidate queries, the current range observer and equality comparisons remain. Scalar inactive lanes do not imply inactive32/128-lane packets, reduced reduction-tree work, free compaction or more receiving throughput.",
            "SANA and LTX observation locations differ. All valid values are counted without extra tail padding; original source hashes and direct FP4 codes are checked. Host execution runs gated and dense graphs for verification, not hardware benchmarking.",
        ],
    )
    for index, old in enumerate(parent["entries"]):
        groups = [
            observe(source, original)
            for source, original in zip(
                source_groups(ROOT, old), old["groups"], strict=True
            )
        ]
        metadata = {
            key: value
            for key, value in old.items()
            if key not in ("groups", "arrays", "arrays_sha256")
        }
        report["entries"].append(dict(**metadata, groups=groups))
        if (index + 1) % 24 == 0:
            save_report(output / "report.json", report)
            print(json.dumps(dict(completed=index + 1)), flush=True)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
