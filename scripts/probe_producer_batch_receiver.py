"""Check batched producer dots/inverse against all frozen scalar-replay hashes."""

import argparse
import json
from pathlib import Path
import resource
import time

import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_lowbit_extension_vision import disk_guard
from producer_batch_receiver import prepare, replay
from producer_zero_headers import quantize

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_producer_batch_receiver.py",
    "producer_batch_receiver.py",
    "producer_batch_dots.py",
    "producer_grid.py",
    "producer_zero_headers.py",
    "producer_grid_stripes.py",
    "producer_exact_winograd.py",
    "producer_grid_winograd.py",
    "producer_coordinate_stream.py",
    "raw_winograd_column_cache.py",
    "one_sided_post_precision.py",
    "exact_dyadic_packing.py",
    "winograd_error_observer.py",
    "winograd_precision_control.py",
    "winograd_rounding.py",
    "winograd_input_encoding.py",
    "winograd_column_scatter.py",
    "winograd_reference.py",
    "frozen_spatial_inputs.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
    "probe_lowbit_extension_vision.py",
)
IDENTITY = (
    "capture",
    "layer",
    "source_arrays_sha256",
    "weight_fp32_sha256",
    "bias_fp32_sha256",
)
WORK = (
    "issued_vectors",
    "low_vectors",
    "high_vectors",
    "zero_coordinate_rows",
    "zero_weight_coordinate_rows",
    "merged_coordinate_vectors",
    "paired_merge_scalar_additions",
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--limit-operators", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.limit_operators <= 48:
        parser.error("bounded1..48 operator prefix required")
    disk_guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(ROOT, SOURCES)
    reference = json.loads(args.reference.read_text())
    assert reference["status"] == "complete" and reference["full_48_operator_coverage"]
    assert len(reference["operators"]) == 48 and not reference["experiments"]["dirty"]
    for name, value in reference["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == value
    work_path = ROOT / reference["work_report"]
    assert digest(work_path) == reference["work_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        reference_report=str(args.reference.resolve().relative_to(ROOT)),
        reference_sha256=digest(args.reference),
        work_report=str(work_path.relative_to(ROOT)),
        work_report_sha256=digest(work_path),
        selected_operators=args.limit_operators,
        available_operators=48,
        operators=[],
        settings=dict(
            device="cpu",
            threads=2,
            source="pixel128 POT8 with tagged zero metadata",
            K=256,
            N=128,
            numerical_batch="all rows of one frozen operator context",
        ),
        limitations=[
            "Software batching and materialized prepared banks/source rows/products accelerate the numerical oracle only. They are NOT new target buffers, clocks, issue cadence or energy savings.",
            "All old source/dot/scaled-output identities and finalFP32 words must match. This preserves the existing approximate numerical contract, not original-network quality or new generated images.",
            "Source preparation uses the established vectorized code-aware oracle; matching tagged-header semantics does not implement physical metadata-only acquisition or bank service.",
            "Logical issued vectors and software matrix calls are separate. No extra receiving matmul selects a format. Prepared transforms remain offline weight work.",
            "Two historical captures/24 layers, not independent samples or complete-network inference. Full task quality remains a subsequent gate.",
        ],
    )
    started = time.monotonic()
    save_report(output / "report.json", report)
    for i, (identity, arrays, weight, bias) in enumerate(operators(ROOT, work_path)):
        if i >= args.limit_operators:
            break
        old = reference["operators"][i]
        assert all(old[k] == identity[k] for k in IDENTITY)
        tagged = quantize(torch.from_numpy(arrays["patches"]))
        assert (
            array_identity(tagged.grid.codes.numpy())
            == old["zero_header_source"]["codes"]
        )
        assert (
            array_identity(tagged.grid.exponents.numpy())
            == old["zero_header_source"]["semantic_exponents"]
        )
        result = replay(tagged.grid, prepare(weight, bias))
        assert result.partials == old["partials"], identity["layer"]
        assert array_identity(result.output) == old["output_identity"], identity[
            "layer"
        ]
        assert all(result.work[k] == old["work"][k] for k in WORK)
        assert result.work["scalar_inverse_additions"] == sum(
            p["scalar_inverse_additions"] for p in old["panels"]
        )
        report["operators"].append(
            dict(
                **identity,
                output_identity=array_identity(result.output),
                partials=result.partials,
                source_statistics=list(result.source_statistics),
                work=result.work,
                output_values_checked=result.output.size,
            )
        )
        save_report(output / "report.json", report)
        print(
            json.dumps(
                dict(
                    operator=i + 1,
                    total=args.limit_operators,
                    layer=identity["layer"],
                    issued_vectors=result.work["issued_vectors"],
                    software_calls=result.work["software_integer_matmul_calls"],
                )
            ),
            flush=True,
        )
    assert len(report["operators"]) == args.limit_operators
    report.update(
        status="complete",
        full_48_operator_coverage=args.limit_operators == 48,
        output_values_checked=sum(
            o["output_values_checked"] for o in report["operators"]
        ),
        partial_records_checked=sum(len(o["partials"]) for o in report["operators"]),
        issued_vectors=sum(o["work"]["issued_vectors"] for o in report["operators"]),
        software_integer_matmul_calls=sum(
            o["work"]["software_integer_matmul_calls"] for o in report["operators"]
        ),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed_seconds=time.monotonic() - started,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
