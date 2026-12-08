"""Bounded frozen-operator gate for the exclusive packed-component receiver.

Reuses hash-bound captures and local weights. Saves statistics and identities,
never tensor copies. This checks execution words, not hardware time or energy.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from cohort_row_identity import row_hashes
from coherent46_receiver import prepare, replay
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators

ROOT = Path(__file__).resolve().parents[1]


def provenance():
    sources = {Path(__file__).name}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path is not None and Path(path).resolve().parent == ROOT / "scripts":
            sources.add(Path(path).name)
    return source_provenance(ROOT, sorted(sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-report", type=Path, required=True)
    parser.add_argument("--operators", type=int, default=12)
    parser.add_argument("--regions", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.operators <= 48 or not 1 <= args.regions <= 4:
        parser.error("1..48 operators and 1..4 frozen regions required")
    args.output.resolve().relative_to(ROOT / "results")
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance(),
        work_report=str(args.work_report.resolve().relative_to(ROOT)),
        work_report_sha256=digest(args.work_report),
        requested_operators=args.operators,
        regions=args.regions,
        operators=[],
        limitations=[
            "Same fixed-minus sum-aware component codes/scales; packing is the established doubled-K real embedding, not a new identity.",
            "Whole-N static prepared-support admission. Larger K and dead prepared forms retain the original three-dot path.",
            "One shared packed source and exclusive prepared banks, with packing assignments and old three-code observation charged. Host arrays do not prove physical SRAM, ports, finite two-return service or energy.",
            "Frozen first regions check numerical execution only. Complete current decoder quality is a separate gate; no new model, capture or output tensor archive.",
        ],
    )
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", report)
    seen = set()
    for identity, data, weight, bias in operators(ROOT, args.work_report):
        shape = data["patches"].shape
        key = identity["capture"], shape[1], len(weight)
        if key in seen:
            continue
        seen.add(key)
        patches = data["patches"][: args.regions]
        original = prepare(weight, bias, weight_guard="sum-aware", sign=-1)
        native = prepare(
            weight,
            bias,
            weight_guard="sum-aware",
            sign=-1,
            product_layout="packed-components-v1",
        )
        record = dict(
            **identity,
            frozen_shape=list(shape),
            tested_shape=list(patches.shape),
            selected_orbits=[list(key) for key in sorted(native.packed_orbits)],
            formats={},
        )
        for fmt in ("fp32", "fp16", "bf16"):
            options = dict(
                source_guard="sum-aware",
                state_format=fmt,
                inverse_layout="ordered-column-rows",
                record_source_rows=True,
            )
            old = replay(patches, original, **options)
            new = replay(patches, native, **options)
            np.testing.assert_array_equal(
                old.output.view(np.uint32), new.output.view(np.uint32)
            )
            assert row_hashes(old.source_statistics) == row_hashes(
                new.source_statistics
            )
            record["formats"][fmt] = dict(
                words_exact=True,
                canonical_rows_exact=True,
                baseline_output=array_identity(old.output),
                packed_output=array_identity(new.output),
                baseline_work=old.work,
                packed_work=new.work,
            )
        report["operators"].append(record)
        save_report(args.output / "report.json", report)
        print(
            "PACKED_RECEIVER",
            len(report["operators"]),
            identity["layer"],
            len(native.packed_orbits),
            flush=True,
        )
        if len(report["operators"]) == args.operators:
            break
    if len(report["operators"]) != args.operators:
        raise ValueError("requested unique frozen geometry scope was not covered")
    report.update(status="complete", **provenance())
    report["summary"] = dict(
        word_and_canonical_row_checks=3 * len(report["operators"]),
        affected_operators=sum(bool(o["selected_orbits"]) for o in report["operators"]),
        selected_orbit_groups=sum(
            len(o["selected_orbits"]) for o in report["operators"]
        ),
    )
    save_report(args.output / "report.json", report)
    print("PACKED_RECEIVER_COMPLETE", report["summary"], flush=True)


if __name__ == "__main__":
    main()
