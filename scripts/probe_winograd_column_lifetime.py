"""Check column-streamed products against all frozen normalized-producer outputs.

Numerical replay is distinct from the parameterized storage ledger. Storage
rows describe hypothetical adjacent cohorts, not adjacency of sampled captures.
No target ports, clocks, energy or complete-layer schedule are inferred.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from exact_dyadic_packing import normalize_integer
from frozen_spatial_inputs import operators
from producer_exact_winograd import prepare_source
from one_sided_post_precision import encode_limit
from winograd_column_lifetime import Geometry, footprint, inverse_columns
from winograd_precision_control import coefficients


ROOT = Path(__file__).resolve().parents[1]


def check_output(patches, weight, bias, case):
    source = prepare_source(patches)
    expanded = np.broadcast_to(source.exponents[None], (16, *source.exponents.shape))
    codes, exponents, _ = normalize_integer(source.codes, expanded)
    _, kernel = coefficients(source.grid.reconstructed().numpy(), weight)
    windows = codes.shape[1]
    groups = (len(weight[0]) + 255) // 256
    output = np.empty((len(patches), len(weight), 4, 4), np.float32)
    products = []
    for panel in range(0, len(weight), 128):
        stop = min(panel + 128, len(weight))

        def partial(row, column, group):
            plane, first = row * 4 + column, group * 256
            last = min(first + 256, weight.shape[1])
            left = codes[plane, :, first:last]
            right = encode_limit(kernel[plane, first:last, panel:stop].T.copy(), 127)
            integer = left.astype(np.float64) @ right.codes.T.astype(np.float64)
            assert (
                np.equal(integer, np.rint(integer)).all()
                and np.abs(integer).max(initial=0) < 2**31
            )
            integer = integer.astype(np.int32)
            value = np.ldexp(
                integer.astype(np.float32), exponents[plane, :, group, None]
            )
            value = value * right.steps[None]
            products.append(
                dict(
                    plane=plane,
                    channel_start=first,
                    output_start=panel,
                    integer_output=array_identity(integer),
                    retired_output=array_identity(value),
                )
            )
            return value

        pieces = inverse_columns(
            partial, groups=groups, windows=windows, outputs=stop - panel
        )
        for tile, (y, x) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
            output[:, panel:stop, y : y + 2, x : x + 2] = pieces[
                tile * len(patches) : (tile + 1) * len(patches)
            ]
    if bias is not None:
        output += bias[None, :, None, None]
    assert array_identity(output) == case["output_identity"]
    return output, products


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "winograd_column_lifetime.py",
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
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.producer.read_text())
    assert source["status"] == "complete"
    precision_path = ROOT / source["precision_report"]
    assert digest(precision_path) == source["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    work = ROOT / precision["source_report"]
    assert digest(work) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        producer_report=str(args.producer.resolve().relative_to(ROOT)),
        producer_report_sha256=digest(args.producer),
        operators=[],
        output_values_checked=0,
        storage_contracts=[],
        limitations=[
            "Storage is a conservative parameterized reservation; no memory ports, physical timing, area or energy.",
            "Adjacent source cohorts are hypothetical geometry, not adjacency of frozen sampled regions.",
            "Column replay imports the previously audited encoding path; it is not an independent quantizer audit.",
            "Whole-layer source production/fanout, traffic, programming and output cadence remain required.",
            "Microbatch storage/work alternatives are analytical, not executed feeder programs or optimal schedules.",
        ],
    )
    save_report(output / "report.json", report)
    geometries = set()
    for identity, data, weight, bias in operators(ROOT, work):
        parent = next(
            o
            for o in source["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        assert all(parent[k] == v for k, v in identity.items())
        case = next(c for c in parent["cases"] if c["key"] == "exact-producer-trim")
        values, products = check_output(data["patches"], weight, bias, case)
        report["output_values_checked"] += values.size
        report["operators"].append(
            dict(**identity, output_identity=array_identity(values), partials=products)
        )
        geometries.add((weight.shape[1], len(weight)))
        save_report(output / "report.json", report)
        print(f"checked {len(report['operators'])}: {identity['layer']}", flush=True)
    for channels, outputs in sorted(geometries):
        for rows, columns in ((1, 1), (2, 2), (4, 4), (8, 8), (16, 16)):
            for name, sw, tw in (
                ("producer-int16-transform", 1, 2),
                ("producer-fp32-transform", 1, 4),
                ("raw-bf16-fp32-transform", 2, 4),
            ):
                for batch, policy in ((0, "reuse"), (64, "reuse"), (64, "recompute")):
                    g = Geometry(
                        rows,
                        columns,
                        channels,
                        outputs,
                        source_word_bytes=sw,
                        transform_word_bytes=tw,
                        transform_rows=batch,
                        stage_policy=policy,
                    )
                    report["storage_contracts"].append(
                        dict(
                            channels=channels,
                            outputs=outputs,
                            region_rows=rows,
                            region_columns=columns,
                            source_route=name,
                            microbatch_schedule_executed=False,
                            **footprint(g),
                        )
                    )
    assert len(report["operators"]) == len(source["operators"])
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
