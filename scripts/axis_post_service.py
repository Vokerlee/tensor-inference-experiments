"""Necessary service for the executed eager inverse graph, not chip timing.

Separates a shared vector ALU from independent add/source-scale/weight-scale
pipelines. Counts are not an energy model or a realizable dependency schedule;
zero-pruned inverse DAGs and frontend/controller work remain separate controls.
"""

import argparse
import gzip
import json
from math import ceil
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def floors(vectors, adds, source_muls, weight_muls, rate):
    if (
        any(
            type(x) is not int or x < 0
            for x in (vectors, adds, source_muls, weight_muls)
        )
        or type(rate) is not int
        or rate < 1
    ):
        raise ValueError(
            "nonnegative counts and positive integer service rate required"
        )
    return dict(
        shared_alu=max(vectors, ceil((adds + source_muls + weight_muls) / rate)),
        independent_1wide_pipelines=max(
            vectors, ceil(adds / rate), source_muls, weight_muls
        ),
        scope="Array1 vector/service tick; shared rate applies to all vector ALU ops, independent rate to adds only with separate1-wide source/weight multiply pipelines. These are necessary ideal-overlap floors for the recorded eager graph, not physical clocks or a feasible schedule.",
    )


def summarize(report):
    result = {}
    for name in report["cases"]:
        cases = [op["cases"][name] for op in report["operators"]]
        vectors = sum(c["work"]["issued_native_int8_vectors"] for c in cases)
        panels = [p for c in cases for p in c["work"]["panels"]]
        counts = dict(
            array_vectors=vectors,
            inverse_scalar_additions=sum(p["inverse_scalar_additions"] for p in panels),
            source_scale_scalar_multiplies=sum(
                p["source_scale_scalar_multiplies"] for p in panels
            ),
            weight_scale_scalar_multiplies=sum(
                p["weight_scale_scalar_multiplies"] for p in panels
            ),
        )
        # All frozen output panels are full N128. No fractional vector service
        # or tail packing is borrowed for arbitrary future shapes.
        if any(op["weight_shape"][0] % 128 for op in report["operators"]):
            raise ValueError("this aggregate demands complete N128 panels")
        scalar = [
            counts[k]
            for k in (
                "inverse_scalar_additions",
                "source_scale_scalar_multiplies",
                "weight_scale_scalar_multiplies",
            )
        ]
        if any(x % 128 for x in scalar):
            raise ValueError("eager scalar counts are not complete vector actions")
        result[name] = dict(
            **counts,
            necessary_eager_post_service={
                str(r): floors(vectors, *(x // 128 for x in scalar), r)
                for r in (1, 2, 4, 8)
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--column", type=Path, required=True)
    parser.add_argument("--row", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    reports = {}
    for axis in ("column", "row"):
        path = getattr(args, axis)
        with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
            report = json.load(stream)
        assert report["status"] == "complete"
        reports[axis] = summarize(report)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            **provenance,
            status="complete",
            axes=reports,
            parents={axis: digest(getattr(args, axis)) for axis in ("column", "row")},
            limitations=[
                "Same eager inverse graph as the executed reference; structurally pruned/fused inverses may be stronger and have different counts.",
                "Aggregate ideal-overlap demand omits finite queues, dependencies, warmup, current range/quantizer/mode work, source/weight banks, transforms and memory ports. Not an achieved chip-time prediction.",
                "Independent pipelines are an explicit hardware/service alternative, not a feature attributed to the target device. A lower stage floor does not imply a lower complete operator floor.",
                "This prevents both inferring energy from scale savings and rejecting postprocessing merely because scalar operations are fewer than MAC operations.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
