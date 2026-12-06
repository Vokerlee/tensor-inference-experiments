"""Verify composed producer/paired-dot/online retirement against old SANA leaves.

Reuses existing frozen activation patches and cached weights. This closes an
arithmetic/composition gate, not new full-network inference or physical timing.
"""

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
from probe_spatial_digit_quality import error_record
from producer_grid import quantize
from producer_online_receiver import replay


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_producer_online_receiver.py",
    "producer_online_receiver.py",
    "producer_coordinate_stream.py",
    "producer_grid.py",
    "producer_grid_stripes.py",
    "producer_exact_winograd.py",
    "producer_grid_winograd.py",
    "exact_dyadic_packing.py",
    "one_sided_post_precision.py",
    "radix_pair_retirement.py",
    "winograd_online_scatter.py",
    "winograd_column_scatter.py",
    "winograd_reference.py",
    "winograd_input_encoding.py",
    "frozen_spatial_inputs.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
    "probe_lowbit_extension_vision.py",
    "probe_spatial_digit_quality.py",
)
IDENTITY = (
    "capture",
    "layer",
    "source_arrays_sha256",
    "weight_fp32_sha256",
    "bias_fp32_sha256",
)


def bound_report(path, sha):
    if digest(path) != sha:
        raise ValueError(f"parent report changed: {path.name}")
    report = json.loads(path.read_text())
    if report["status"] != "complete":
        raise ValueError("a completed parent report is required")
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stream-proof", type=Path, required=True)
    parser.add_argument("--limit-operators", type=int, default=48)
    parser.add_argument("--zero-aware-headers", action="store_true")
    parser.add_argument("--column-cache", action="store_true")
    parser.add_argument("--reference-composition", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.limit_operators <= 48:
        parser.error("a bounded 1..48 operator prefix is required")
    if args.zero_aware_headers != (args.reference_composition is not None):
        parser.error("zero-aware headers require the matched old composition report")
    if args.column_cache and not args.zero_aware_headers:
        parser.error("retained columns require zero-aware headers and their old replay")
    disk_guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    extras = (("producer_zero_headers.py",) if args.zero_aware_headers else ()) + (
        ("producer_column_stream.py", "raw_winograd_column_cache.py")
        if args.column_cache
        else ()
    )
    provenance = source_provenance(ROOT, (*SOURCES, *extras))
    reference = None
    if args.reference_composition is not None:
        reference = bound_report(
            args.reference_composition, digest(args.reference_composition)
        )
        assert (
            reference["full_48_operator_coverage"] and len(reference["operators"]) == 48
        )
        assert (
            reference["settings"].get("zero_aware_headers", False) == args.column_cache
        )
        assert reference["settings"].get("column_cache", False) is False
    source = bound_report(args.source, digest(args.source))
    stream = bound_report(args.stream_proof, digest(args.stream_proof))
    producer = bound_report(
        ROOT / source["producer_report"], source["producer_report_sha256"]
    )
    precision = bound_report(
        ROOT / producer["precision_report"], producer["precision_report_sha256"]
    )
    work_path = ROOT / precision["source_report"]
    bound_report(work_path, precision["source_report_sha256"])
    assert stream["source_report_sha256"] == source["producer_report_sha256"]
    assert len(source["operators"]) == len(stream["operators"]) == 48
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        stream_proof=str(args.stream_proof.resolve().relative_to(ROOT)),
        stream_proof_sha256=digest(args.stream_proof),
        work_report=str(work_path.relative_to(ROOT)),
        work_report_sha256=digest(work_path),
        selected_operators=args.limit_operators,
        available_operators=48,
        settings=dict(
            device="cpu",
            dtype="actual INT8/INT32 dots -> row-paired FP32 -> source POT scale -> prepared W8 scale -> online inverse",
            threads=2,
            zero_aware_headers=args.zero_aware_headers,
        ),
        operators=[],
        limitations=[
            "Same two historical SANA source captures, not independent samples, final-network inference or semantic generation quality. Every new scaled leaf/output must match the old column-scatter arithmetic, not late-inverse arithmetic.",
            "Each context serves all spatial rows before changing prepared weights. Only present source digit rows with nonzero prepared weight panels execute products. Fingerprint I32 merges are offline checks of already computed dots, never additional GEMMs or decisions.",
            "Source grids/window gathers, transformed kernel preparation and full output assembly are offline caller/validation storage, not a physical scratchpad implementation. The reported small transform/digit buffers alone are not complete memory footprints.",
            "One pair register plus one padded retired vector are additional to the six-plane collector. Common headers, source ownership, weight banks, asynchronous metadata queues and controls require separate reservations.",
            "Masks/exponents are consumed synchronously here. Conservative async FIFO payload bounds do not prove latency, bank service, DMA overlap, backpressure scheduling or clock throughput.",
            "INT8 K256/N128 is a proposed numerical receiver geometry, not a confirmed native target datatype. No port change, native low-bit throughput or physical energy is measured; CPU execution duration is not hardware time.",
        ],
    )
    if reference is not None:
        report.update(
            reference_composition=str(
                args.reference_composition.resolve().relative_to(ROOT)
            ),
            reference_composition_sha256=digest(args.reference_composition),
        )
        report["limitations"].extend(
            [
                "ZERO=-32768 is a new reserved I16 header symbol, not a feature silently assumed in the old format. It is emitted from the already computed current-cell maximum, without a second source-code reduction. Old semantic I32 grid metadata remains only for numerical comparison.",
                "Metadata-only acquisition removes the empty-cell code scan, not source reads used by the transform or offline domain/provenance validation. Physical writer/packing/header delivery and queue costs remain separate; no energy gain is established.",
            ]
        )
    if args.column_cache:
        from producer_column_stream import ColumnRows

        report["settings"]["column_cache"] = True
        report["limitations"].append(
            "Retained separable columns allocate4*M*K INT16 values per current K group, reused across four vertical contexts. Source alignment uses and transform additions decrease; new I16 reads/writes and storage are charged separately. Column fingerprints/range reductions are offline validation, not runtime decisions. Physical packing/ports and joint arena fit remain unproved."
        )
    for index, (identity, arrays, weight, bias) in enumerate(
        operators(ROOT, work_path)
    ):
        if index >= args.limit_operators:
            break
        old, old_stream = source["operators"][index], stream["operators"][index]
        assert all(old[key] == old_stream[key] == identity[key] for key in IDENTITY)
        header_provider, header_record = None, None
        if args.zero_aware_headers:
            from producer_zero_headers import (
                MetadataHeaders,
                ZERO,
                quantize as tagged_quantize,
            )

            tagged = tagged_quantize(torch.from_numpy(arrays["patches"]))
            grid = tagged.grid
            original_grid = producer["operators"][index]["producer"]
            assert array_identity(grid.codes.numpy()) == original_grid["producer_codes"]
            assert (
                array_identity(grid.exponents.numpy())
                == original_grid["producer_exponents"]
            )
            header_provider = MetadataHeaders(tagged.headers.numpy(), grid.shape[1])
            header_record = dict(
                format="signed-I16 bounded-POT-exponent-or-ZERO-minus32768",
                tagged_metadata=array_identity(tagged.headers.numpy()),
                metadata_payload_bytes=tagged.headers.numel() * 2,
                old_declared_i16_payload_bytes=grid.exponents.numel() * 2,
                empty_source_cells=int((tagged.headers == ZERO).sum()),
                total_source_cells=tagged.headers.numel(),
                codes=array_identity(grid.codes.numpy()),
                semantic_exponents=array_identity(grid.exponents.numpy()),
            )
        else:
            grid = quantize(
                torch.from_numpy(arrays["patches"]), group=128, spatial=1, bits=8
            )
        result = replay(
            grid,
            weight,
            bias,
            header_provider=header_provider,
            row_provider_factory=ColumnRows if args.column_cache else None,
        )
        baseline = next(c for c in old["cases"] if c["key"] == "column-scatter")
        assert array_identity(result.output) == baseline["output_identity"]
        metrics, _ = error_record(result.output, arrays["reference_fp64"])
        assert metrics == baseline["metrics"]
        expected = {
            (p["plane"], p["channel_start"], p["output_start"]): p
            for p in old["partials"]
        }
        source_rows = {
            (g["channel_start"], 4 * c["coordinate"] + c["column"]): c
            for g in old_stream["groups"]
            for c in g["coordinates"]
        }
        assert len(result.partials) == len(expected)
        for row in result.partials:
            original = expected.pop(
                (row["plane"], row["channel_start"], row["output_start"])
            )
            for key in (
                "integer_output",
                "retired_output",
                "weight_codes",
                "weight_steps",
            ):
                assert row[key] == original[key], (identity["layer"], key)
            codes = source_rows[row["channel_start"], row["plane"]]
            assert row["source_codes"]["sha256"] == codes["code_sha256"]
            assert row["source_exponents"]["sha256"] == codes["exponent_i32_sha256"]
            assert row["presence_histogram"] == codes["presence_histogram"]
            assert row["issued_vectors"] == original["issued_vectors"]
        assert not expected
        assert result.work["issued_vectors"] == old["work"]["issued_vectors"]
        if reference is not None:
            matched = reference["operators"][index]
            assert all(matched[key] == identity[key] for key in IDENTITY)
            assert result.partials == matched["partials"]
            if not args.column_cache:
                assert result.panels == matched["panels"]
            else:
                for panel, previous in zip(
                    result.panels, matched["panels"], strict=True
                ):
                    for key, value in previous.items():
                        assert panel[key] == (
                            value // 2 if key == "transform_scratch_bytes" else value
                        )
                    assert panel["producer_column_cache_bytes"] == 8 * panel[
                        "windows"
                    ] * min(grid.shape[1], 256)
            for key, value in matched["work"].items():
                expected_value = 0 if key == "source_header_values_examined" else value
                if args.column_cache:
                    if key == "alignment_source_value_reads":
                        expected_value = value // 2
                    elif key == "transform_scalar_additions":
                        expected_value = value // 3 * 2
                assert result.work[key] == expected_value
            if args.column_cache:
                assert (
                    result.work["column_i16_reads"]
                    == matched["work"]["alignment_source_value_reads"] // 2
                )
                assert (
                    result.work["column_i16_writes"]
                    == matched["work"]["alignment_source_value_reads"] // 4
                )
                assert result.work["columns_prepared"] == 4 * sum(
                    p["groups"] for p in result.panels
                )
            assert (
                header_record["metadata_payload_bytes"]
                == header_record["old_declared_i16_payload_bytes"]
            )
        report["operators"].append(
            dict(
                **identity,
                output_identity=array_identity(result.output),
                metrics=metrics,
                partials=result.partials,
                panels=result.panels,
                work=result.work,
                output_values_checked=result.output.size,
                zero_header_source=header_record,
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {index + 1}/{args.limit_operators}: all source/dot/retired/output leaves match",
            flush=True,
        )
    assert len(report["operators"]) == args.limit_operators
    report.update(
        status="complete",
        full_48_operator_coverage=args.limit_operators == 48,
        output_values_checked=sum(
            row["output_values_checked"] for row in report["operators"]
        ),
        partial_records_checked=sum(
            len(row["partials"]) for row in report["operators"]
        ),
        issued_vectors=sum(
            row["work"]["issued_vectors"] for row in report["operators"]
        ),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed_seconds=time.monotonic() - started,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
