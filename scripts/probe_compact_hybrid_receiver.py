"""Join existing hybrid precision with bounded source and row inverse lifetimes.

Old source and intermediate hashes are historical controls. A separate declared
FP32 inverse graph checks the new receiving schedule; final old output equality
is recorded rather than assumed. All extra oracle work is offline validation.
"""

import argparse
import gc
import json
from pathlib import Path
import resource
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from compact_f2_source_cache import SourceCache
from compact_range_carry_source import PacketRows, prepare
from experiment_evidence import local_checkpoint, save_report, source_provenance
from probe_common_k_precision import (
    CachedParameters,
    REPOSITORY,
    REVISION,
    metrics,
    prepare_weights,
)
from probe_streaming_f2_receiver import receive
from probe_spatial_digit_quality import error_record
from winograd_column_scatter import ColumnScatter, assemble_tiles

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "compact_range_carry_source.py",
    "probe_streaming_f2_receiver.py",
    "range_carry_precision.py",
    "post_affine_control.py",
    "one_sided_post_precision.py",
    "winograd_precision_control.py",
    "activation_high_correction.py",
    "producer_affine_quant.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
    "probe_common_k_precision.py",
    "common_k_precision.py",
    "row_streamed_f2_inverse.py",
    "streaming_late_inverse.py",
    "compact_f2_source_cache.py",
    "raw_winograd_retention.py",
    "integer_partial_inventory.py",
    "affine_f2_source_provider.py",
    "affine_f2_header_cache.py",
    "winograd_column_scatter.py",
    "probe_spatial_digit_quality.py",
    "spatial_digit_execution.py",
    "probe_spatial_affine_winograd.py",
    "regional_int8_quantization.py",
    "spatial_affine_winograd.py",
)


def canonical_inverse(scaled, steps, bias, mode):
    groups, _, windows, outputs = scaled.shape
    collector = ColumnScatter(
        groups=groups if mode == "early" else 1, windows=windows, outputs=outputs
    )
    if mode == "late":
        accumulated = np.zeros((16, windows, outputs), np.float32)
        for g in range(groups):
            value = scaled[g] * steps[g, :, None, :]
            if g == 0:
                accumulated[:] = value
            else:
                np.add(accumulated, value, out=accumulated)
        for column in range(4):
            collector.push(0, column, accumulated[np.arange(4) * 4 + column])
    else:
        for g in range(groups):
            for column in range(4):
                planes = np.arange(4) * 4 + column
                collector.push(g, column, scaled[g, planes] * steps[g, planes, None, :])
    output = assemble_tiles(collector.finish())
    if bias is not None:
        output += bias[None, :, None, None]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--hybrid", type=Path, required=True)
    parser.add_argument("--row-mode", choices=("early", "late"), required=True)
    parser.add_argument("--im2col-reserve-bytes", type=int, required=True)
    parser.add_argument("--operator-limit", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.operator_limit <= 12:
        parser.error("one through twelve operators required")
    parents = [
        json.loads(path.read_text())
        for path in (args.source, args.weights, args.hybrid)
    ]
    assert (
        all(r["status"] == "complete" for r in parents)
        and parents[0]["full_12_operator_coverage"]
    )
    lookup = {(o["capture"], o["layer"]): o for o in parents[2]["operators"]}
    banks = {
        (o["capture"], o["layer"]): next(c for c in o["cases"] if c["key"] == "a8w8")[
            "groups"
        ]
        for o in parents[1]["operators"]
    }
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **source_provenance(ROOT, SOURCES),
        row_mode=args.row_mode,
        im2col_reserve_bytes=args.im2col_reserve_bytes,
        input_reports=[
            dict(path=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
            for p in (args.source, args.weights, args.hybrid)
        ],
        operators=[],
        limitations=[
            "Same twelve frozen C512/O512 operators, not a new input or complete neural trajectory.",
            "Original two DIV encodings and range-carry-t4-g1 selector are reused. Sparse slots have fixed worst-case capacity, not a new variable allocator.",
            "Wide source and intermediate arrays are offline hash/inverse oracles outside modeled ARG/RESULT. They are never used to choose precision.",
            "Native INT8 mode is proposed. Logical memory/context counts and CPU execution do not establish physical ports, hardware cycles or energy.",
            "Final equality to the older Torch inverse is recorded separately from matching its source/integer/source-scaled boundaries and the new declared inverse graph.",
        ]
    )
    save_report(destination / "report.json", report)
    parameters = CachedParameters(
        local_checkpoint(REPOSITORY, REVISION)
        / "vae/diffusion_pytorch_model.safetensors"
    )
    for op in parents[0]["operators"][: args.operator_limit]:
        old = lookup[op["capture"], op["layer"]]
        for key in (
            "source_arrays",
            "source_arrays_sha256",
            "weight_fp32_sha256",
            "bias_fp32_sha256",
        ):
            assert op[key] == old[key]
        control = next(c for c in old["cases"] if c["name"] == "range-carry-t4-g1")
        path = ROOT / op["source_arrays"]
        assert digest(path) == op["source_arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            patches, reference = data["patches"], data["reference_fp64"]
        weight = parameters.read_bf16(
            "decoder." + op["layer"] + ".weight",
            (512, 512, 3, 3),
            op["weight_fp32_sha256"],
        )
        bias = parameters.read_bf16(
            "decoder." + op["layer"] + ".bias", (512,), op["bias_fp32_sha256"]
        )
        quantized, scales, weight_preparation = prepare_weights(
            weight, banks[op["capture"], op["layer"]]
        )
        weights, steps = quantized[0], scales[0]
        del quantized, scales, weight
        cache = prepare(patches, im2col_reserve_bytes=args.im2col_reserve_bytes)
        codes = np.empty_like(cache.low, dtype=np.int32)
        source_groups = []
        for g in range(cache.groups):
            first = g * 256
            for p in range(16):
                for u in range(cache.windows):
                    cache.decode(p, u, g, codes[p, u, first : first + 256])
            fields = dict(
                source_codes=array_identity(codes[:, :, first : first + 256]),
                source_steps=array_identity(cache.steps[g]),
                source_centers=array_identity(cache.centers[g]),
                refined_identity=array_identity(cache.counts[g] > 0),
            )
            for key, value in fields.items():
                assert value == control["groups"][g][key], (op["layer"], g, key)
            assert cache.selection[g] == control["groups"][g]["selection"]
            source_groups.append(fields)
        oracle = SourceCache(codes, cache.steps, cache.centers, cache.reservation)
        integer = np.empty((cache.groups, 16, cache.windows, 512), np.int32)
        scaled = np.empty(integer.shape, np.float32)
        covered = np.zeros((*integer.shape[:3], 4), bool)

        def observe(p, g, u, n, i, s):
            assert not covered[g, p, u, n // 128]
            integer[g, p, u, n : n + 128] = i
            scaled[g, p, u, n : n + 128] = s
            covered[g, p, u, n // 128] = True

        reader = PacketRows(cache, inverse=args.row_mode, panels=4)
        output, work, panels = receive(
            oracle,
            weights,
            steps,
            bias,
            row_mode=args.row_mode,
            current_source=reader,
            observe_partial=observe,
        )
        reader_work = reader.finish()
        assert covered.all()
        work["selected_fine_rows"] = int(np.count_nonzero(cache.counts))
        for g, fields in enumerate(source_groups):
            fields.update(
                integer_output_identity=array_identity(integer[g]),
                fp32_source_retirement_identity=array_identity(scaled[g]),
            )
            for key in ("integer_output_identity", "fp32_source_retirement_identity"):
                assert fields[key] == control["groups"][g][key], (op["layer"], g, key)
        canonical = canonical_inverse(scaled, steps, bias, args.row_mode)
        np.testing.assert_array_equal(output.view(np.uint32), canonical.view(np.uint32))
        measured = metrics(output, reference)
        historical_measured, _ = error_record(output, reference)
        same_final = array_identity(output) == control["output_identity"]
        if same_final:
            assert historical_measured == control["metrics"]
        row = dict(
            capture=op["capture"],
            layer=op["layer"],
            source_arrays=op["source_arrays"],
            source_arrays_sha256=op["source_arrays_sha256"],
            historical_source_and_retirement_verified=True,
            canonical_inverse_bits_verified=True,
            original_final_bits_match=same_final,
            original_output_identity=control["output_identity"],
            original_metrics=control["metrics"],
            output_identity=array_identity(output),
            metrics=measured,
            historical_regional_metrics=historical_measured,
            source_groups=source_groups,
            selection=cache.selection,
            argument_reservation=cache.reservation,
            actual_cache_bytes=cache.retained_bytes,
            reader=reader_work,
            result_panels=panels,
            work=work,
            weight_preparation=weight_preparation,
            actual_sparse_entries=int(cache.counts.sum()),
            fixed_sparse_capacity_entries=cache.reservation["sparse_capacity_entries"],
            logical_rhs_sparse_row_read_bytes=128 * work["sparse_128_lane_steps"],
        )
        report["operators"].append(row)
        save_report(destination / "report.json", report)
        print(
            json.dumps(
                dict(
                    capture=op["capture"],
                    layer=op["layer"],
                    old_final_match=same_final,
                    cache_bytes=cache.retained_bytes,
                    sparse_entries=row["actual_sparse_entries"],
                    output_hash=row["output_identity"]["sha256"],
                )
            ),
            flush=True,
        )
        del (
            patches,
            reference,
            weights,
            steps,
            cache,
            codes,
            oracle,
            integer,
            scaled,
            covered,
            reader,
            output,
            canonical,
        )
        gc.collect()
    assert "torch" not in sys.modules
    report.update(
        status="complete",
        full_12_operator_coverage=args.operator_limit == 12,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(destination / "report.json", report)


if __name__ == "__main__":
    main()
