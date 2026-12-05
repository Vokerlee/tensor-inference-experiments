"""Replay current producer digits, known inverse orders and finite lifetimes."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from producer_stripe_receiver import replay
from stripe_replay_statistics import measure
from winograd_stripe_lifetime import Geometry, witness


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "producer_grid_stripes.py",
    "winograd_column_scatter.py",
    "producer_stripe_receiver.py",
    "stripe_replay_statistics.py",
    "winograd_stripe_lifetime.py",
    "producer_exact_winograd.py",
    "producer_grid.py",
    "producer_grid_winograd.py",
    "winograd_input_encoding.py",
    "exact_dyadic_packing.py",
    "one_sided_post_precision.py",
    "winograd_precision_control.py",
    "winograd_error_observer.py",
    "winograd_reference.py",
    "integer_winograd.py",
    "winograd_streaming.py",
    "spatial_affine_winograd.py",
    "spatial_digit_execution.py",
    "probe_spatial_digit_quality.py",
    "frozen_spatial_inputs.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--columns", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, *SOURCES))
    producer = json.loads(args.producer.read_text())
    columns = json.loads(args.columns.read_text())
    assert producer["status"] == columns["status"] == "complete"
    assert columns["producer_report_sha256"] == digest(args.producer)
    precision_path = ROOT / producer["precision_report"]
    assert digest(precision_path) == producer["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    work_path = ROOT / precision["source_report"]
    assert digest(work_path) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        producer_report=str(args.producer.resolve().relative_to(ROOT)),
        producer_report_sha256=digest(args.producer),
        column_report=str(args.columns.resolve().relative_to(ROOT)),
        column_report_sha256=digest(args.columns),
        operators=[],
        lifetimes=[],
        limitations=[
            "Same frozen48 operators and two captured sources, not new model inputs, final-network or semantic-quality results.",
            "Known inverse-before-K schedules are comparison controls, not a new algorithm/novelty claim.",
            "All source cells are quantized once; views of that grid do not establish physical DMA gathers or bank service.",
            "FP32 exact-pack equivalence is checked; unsupported or lossy-reconciliation cases are retained explicitly.",
            "Numerical reference/control arrays are offline instrumentation, not measured hardware footprints.",
            "Lifetime witnesses are serialized typed buffer events; ports, latency, overlap, codec/statistic throughput and energy remain unmeasured.",
            "Adjacent-cohort memory shapes are hypothetical and distinct from sampled frozen patch adjacency.",
            "Prepared-source/weight general-memory retention and valid output sinks do not prove whole-network64MiB residency.",
        ],
    )
    shapes = set()
    for identity, data, weight, bias in operators(ROOT, work_path):
        matches = lambda row: (row["capture"], row["layer"]) == (
            identity["capture"],
            identity["layer"],
        )
        parent = next(o for o in producer["operators"] if matches(o))
        old_columns = next(o for o in columns["operators"] if matches(o))
        assert all(parent[k] == old_columns[k] == v for k, v in identity.items())
        case = next(c for c in parent["cases"] if c["key"] == "exact-producer-trim")
        result = replay(
            data["patches"],
            weight,
            bias,
            reference_case=case,
            reference_partials=old_columns["partials"],
        )
        cases, arrays = measure(result.outputs, data["reference_fp64"])
        assert cases[0]["metrics"] == case["metrics"]
        path = output / f"operator{len(report['operators']):03d}.npz"
        np.savez_compressed(path, **arrays)
        report["operators"].append(
            dict(
                **identity,
                cases=cases,
                partials=result.partials,
                stripes=result.stripes,
                work=result.work,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        shapes.add((weight.shape[1], len(weight)))
        save_report(output / "report.json", report)
        print(
            f"operator {len(report['operators'])}: {identity['layer']}, all parent leaves reproduced",
            flush=True,
        )
    assert (
        len(report["operators"])
        == len(producer["operators"])
        == len(columns["operators"])
    )
    for channels, outputs in sorted(shapes):
        for rows, cols in ((1, 1), (2, 2), (4, 4), (8, 8), (16, 16)):
            for width in (2, 4):
                for schedule in ("retained-late", "stripe-late", "stripe-scatter"):
                    g = Geometry(
                        rows,
                        cols,
                        channels,
                        outputs,
                        transform_bytes=width,
                        schedule=schedule,
                    )
                    record = witness(g)
                    path = output / f"lifetime{len(report['lifetimes']):03d}.json.gz"
                    path.write_bytes(
                        gzip.compress(
                            json.dumps(record, separators=(",", ":")).encode(), mtime=0
                        )
                    )
                    report["lifetimes"].append(
                        dict(
                            geometry=asdict(g),
                            summary={k: v for k, v in record.items() if k != "trace"},
                            witness=str(path.relative_to(ROOT)),
                            witness_sha256=digest(path),
                        )
                    )
        save_report(output / "report.json", report)
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)
    print(
        json.dumps(
            dict(
                status=report["status"],
                operators=len(report["operators"]),
                lifetimes=len(report["lifetimes"]),
                maximum_rss_kib=report["maximum_rss_kib"],
            )
        )
    )


if __name__ == "__main__":
    main()
