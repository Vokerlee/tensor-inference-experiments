"""Frozen INT8 source-cache and streamed F2 inverse receiving verification.

Numerical execution and declared ARG/RESULT capacity are separate evidence.
Provider dots retain independent offline checks. No target cycles, energy,
bank-port service, full neural trajectory or new quantization claim follows.
"""

import argparse
import gc
import json
from pathlib import Path
import resource
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from common_k_precision import _dot
from compact_f2_source_cache import prepare as prepare_cache
from experiment_evidence import local_checkpoint, save_report, source_provenance
from probe_common_k_precision import (
    CachedParameters,
    REPOSITORY,
    REVISION,
    prepare_weights,
    metrics,
)
from streaming_late_inverse import Geometry, LateInverse
from row_streamed_f2_inverse import Geometry as RowGeometry, RowInverse
from affine_f2_source_provider import CurrentSource

ROOT = Path(__file__).resolve().parents[1]


def commit_windows(output, panel, windows):
    """Write directly into the external output sink, without a panel copy."""
    regions = len(windows) // 4
    for y in range(2):
        for x in range(2):
            start = (2 * y + x) * regions
            output[:, panel : panel + 128, 2 * y : 2 * y + 2, 2 * x : 2 * x + 2] = (
                windows[start : start + regions]
            )


def receive(
    cache,
    codes,
    steps,
    bias,
    *,
    row_mode=None,
    current_source=None,
    observe_partial=None
):
    windows = cache.codes.shape[1]
    groups = cache.codes.shape[2] // 256
    outputs = codes.shape[-1]
    if observe_partial is not None and row_mode is None:
        raise ValueError("offline partial observation requires a row receiver")
    if current_source is not None and (
        row_mode != current_source.inverse
        or windows != current_source.windows
        or groups != current_source.groups
        or outputs != 128 * current_source.panels
    ):
        raise ValueError("current source geometry must match the row receiver")
    work = dict(
        low_array_vectors=0,
        sparse_high_vectors=0,
        sparse_128_lane_steps=0,
        independent_dot_words_checked=0,
        k_integer_additions=0,
        k_fp32_additions=0,
        inverse_fp32_additions=0,
        source_scale_products=0,
        weight_scale_products=0,
        affine_correction_vectors=0,
        sumw_context_bytes=0,
        source_range_values=cache.reservation["source_range_values"],
        source_division_values=cache.reservation["source_division_values"],
        range_rows=16 * windows * groups,
        selected_fine_rows=0,
    )
    sums = np.stack(
        [
            codes[:, group * 256 : (group + 1) * 256].sum(axis=1, dtype=np.int32)
            for group in range(groups)
        ]
    )
    assert np.abs(sums).max() <= 32767
    sums = sums.astype(np.int16)
    result = np.empty((windows // 4, outputs, 4, 4), np.float32)
    panels = []
    for panel in range(0, outputs, 128):
        if row_mode is not None:
            collector = RowInverse(RowGeometry(groups, windows, 4096, mode=row_mode))
            contexts = 0

            def factory(row, column, group):
                nonlocal contexts
                contexts += 1
                plane, first = 4 * row + column, 256 * group
                bank = np.ascontiguousarray(
                    codes[plane, first : first + 256, panel : panel + 128]
                )
                weight_step = steps[group, plane, panel : panel + 128].copy()
                weight_sum = sums[group, plane, panel : panel + 128].copy()
                work["sumw_context_bytes"] += weight_sum.nbytes
                get_source = (
                    current_source.context(row, column, group)
                    if current_source is not None
                    else None
                )

                def writer(window, destination):
                    source_codes = cache.codes[plane, window, first : first + 256]
                    source_step = cache.steps[group, plane, window]
                    source_center = cache.centers[group, plane, window]
                    if get_source is not None:
                        actual_codes, actual_step, actual_center = get_source(window)
                        # Offline oracle only; no full source cache is needed by
                        # the current-row/column hardware lifetime contract.
                        np.testing.assert_array_equal(actual_codes, source_codes)
                        assert actual_step.view(np.uint32) == source_step.view(
                            np.uint32
                        )
                        assert actual_center == source_center
                        source_codes, source_step, source_center = (
                            actual_codes,
                            actual_step,
                            actual_center,
                        )
                    integer = _dot(
                        source_codes[None].astype(np.int32),
                        bank,
                        work,
                    )[0]
                    center = np.int32(source_center)
                    integer += center * weight_sum.astype(np.int32)
                    assert np.abs(integer).max() < 2**24
                    np.multiply(
                        integer,
                        source_step,
                        out=destination,
                        dtype=np.float32,
                    )
                    if observe_partial is not None:
                        integer_view, scaled_view = integer.view(), destination.view()
                        integer_view.flags.writeable = scaled_view.flags.writeable = (
                            False
                        )
                        observe_partial(
                            plane, group, window, panel, integer_view, scaled_view
                        )
                    np.multiply(destination, weight_step, out=destination)
                    work["affine_correction_vectors"] += int(center != 0)
                    work["source_scale_products"] += integer.size
                    work["weight_scale_products"] += integer.size

                return writer

            collector.consume(factory)
            regions = windows // 4

            def sink(y, x, window, value):
                subtile, region = divmod(window, regions)
                result[
                    region,
                    panel : panel + 128,
                    2 * (subtile // 2) + y,
                    2 * (subtile % 2) + x,
                ] = value

            collector.commit(sink)
            record = collector.summary()
            assert contexts == record["provider_contexts"] == 16 * groups
            work["k_fp32_additions"] += record["k_fp32_additions"]
            work["inverse_fp32_additions"] += record["inverse_fp32_additions"]
            record.update(
                panel=panel,
                weight_contexts=contexts,
                logical_weight_code_load_bytes=contexts * 256 * 128,
                logical_weight_scale_load_bytes=contexts * 128 * 4,
                logical_weight_sum_load_bytes=contexts * 128 * 2,
            )
            panels.append(record)
            continue
        collector = LateInverse(Geometry(groups, windows, 2 * windows * 128 * 4 + 4096))

        def provider(row, column, group, destination):
            plane = 4 * row + column
            first = 256 * group
            # Physical context copy: one contiguous signed8 K256/N128 bank.
            bank = np.ascontiguousarray(
                codes[plane, first : first + 256, panel : panel + 128]
            )
            weight_step = steps[group, plane, panel : panel + 128].copy()
            weight_sum = sums[group, plane, panel : panel + 128].copy()
            integer = _dot(
                cache.codes[plane, :, first : first + 256].astype(np.int32), bank, work
            )
            center = cache.centers[group, plane]
            integer += center[:, None].astype(np.int32) * weight_sum.astype(np.int32)
            assert np.abs(integer).max() < 2**24
            # Cast exactly once before the same two ordered FP32 products.
            np.multiply(
                integer,
                cache.steps[group, plane, :, None],
                out=destination,
                dtype=np.float32,
            )
            np.multiply(destination, weight_step, out=destination)
            work["affine_correction_vectors"] += int(np.count_nonzero(center))
            work["sumw_context_bytes"] += weight_sum.nbytes
            work["source_scale_products"] += integer.size
            work["weight_scale_products"] += integer.size

        collector.consume(provider)
        commit_windows(result, panel, collector.finish())
        record = collector.summary()
        work["k_fp32_additions"] += record["k_fp32_additions"]
        work["inverse_fp32_additions"] += record["inverse_fp32_additions"]
        record.update(
            panel=panel,
            weight_contexts=16 * groups,
            logical_weight_code_load_bytes=16 * groups * 256 * 128,
            logical_weight_scale_load_bytes=16 * groups * 128 * 4,
            logical_weight_sum_load_bytes=16 * groups * 128 * 2,
        )
        panels.append(record)
    if current_source is not None:
        for key in ("source_range_values", "source_division_values", "range_rows"):
            work[key] = current_source.work[key]
    if bias is not None:
        result += bias[None, :, None, None]
    return result, work, panels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Complete earlier twelve-operator factor report",
    )
    p.add_argument(
        "--weights", type=Path, required=True, help="Original weight-bank hash report"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--operator-limit", type=int, default=12)
    p.add_argument("--source-mode", choices=("all", "direct", "column"), default="all")
    p.add_argument("--header-mode", choices=("local", "cohort"), default="local")
    p.add_argument(
        "--row-mode",
        choices=("early", "late"),
        help="Use matched two-register row schedules instead of the matrix provider",
    )
    p.add_argument(
        "--im2col-reserve-bytes",
        type=int,
        required=True,
        help="Explicit modeled reservation; not inferred actual hardware size",
    )
    args = p.parse_args()
    if not 1 <= args.operator_limit <= 12:
        p.error("operator limit must be one through twelve")
    if args.source_mode != "all" and args.row_mode is None:
        p.error("current source modes require an explicit row inverse")
    if args.header_mode == "cohort" and args.source_mode == "all":
        p.error("cohort header replay requires a current direct/column source")
    source = json.loads(args.source.read_text())
    weights = json.loads(args.weights.read_text())
    assert (
        source["status"] == weights["status"] == "complete"
        and source["full_12_operator_coverage"]
    )
    banks = {
        (op["capture"], op["layer"]): next(
            c for c in op["cases"] if c["key"] == "a8w8"
        )["groups"]
        for op in weights["operators"]
    }
    del weights
    gc.collect()
    provenance = source_provenance(
        ROOT,
        (
            "probe_streaming_f2_receiver.py",
            "streaming_late_inverse.py",
            "compact_f2_source_cache.py",
            "raw_winograd_retention.py",
            "common_k_precision.py",
            "producer_affine_quant.py",
            "winograd_column_scatter.py",
            "probe_common_k_precision.py",
            "integer_partial_inventory.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
            "row_streamed_f2_inverse.py",
            "affine_f2_source_provider.py",
            "affine_f2_header_cache.py",
        ),
    )
    parameters = CachedParameters(
        local_checkpoint(REPOSITORY, REVISION)
        / "vae/diffusion_pytorch_model.safetensors"
    )
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        weight_report=str(args.weights.resolve().relative_to(ROOT)),
        weight_report_sha256=digest(args.weights),
        im2col_reserve_bytes=args.im2col_reserve_bytes,
        row_mode=args.row_mode,
        source_mode=args.source_mode,
        header_mode=args.header_mode,
        operators=[],
        limitations=[
            "Same frozen twelve operators, not a new input or whole-network inference. Local affine8/local-W8 quantizers are unchanged.",
            "Capacity reservations include disjoint BF16 sources, compact source codes/headers, one W bank/headers, declared scratch and explicit im2col scenario. They do not prove physical banking, ports, DMA or graph-wide residency.",
            "Matrix providers declare two result planes plus4KiB scratch beyond eight collector planes. Row providers declare4KiB scratch beyond six/ seven planes and two N128 registers. Python/BLAS and independent FP64 oracle allocations are not a physical hardware allocation proof.",
            "Target native INT8 mode is proposed; fixed512B array output remains paid. No GPU/CPU timing is treated as accelerator cycles or energy.",
            "Compact source caching, horizontal transform retention and late inverse are established strong controls, not new quantization principles.",
            "Current direct/column modes use the full compact cache only as an offline row oracle. Modeled ARG excludes that oracle, includes caller-owned disjoint BF16 source patches and charges repeated source preparation across N panels. Operand uses are not verified physical SRAM accesses.",
            "Cohort header mode observes only first-panel ranges for the same immutable input, then replays exact DIV/RNE encoding. It charges the global header table and separate encoder/receiver reads; the initialization bitmap is offline verification state, not an asserted hardware requirement. Headers are not shared across different input cohorts.",
        ]
    )
    save_report(destination / "report.json", report)
    for op in source["operators"][: args.operator_limit]:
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
        quantized, scales, preparation = prepare_weights(
            weight, banks[op["capture"], op["layer"]]
        )
        codes, steps = quantized[0], scales[0]
        del quantized, scales, weight
        cache = prepare_cache(patches, im2col_reserve_bytes=args.im2col_reserve_bytes)
        baseline = next(
            c for c in op["cases"] if c["case"] == "local-zp8-local-w8-early"
        )
        cached = []
        for group in range(2):
            fields = dict(
                codes=array_identity(
                    cache.codes[..., 256 * group : 256 * (group + 1)].astype(np.int32)
                ),
                steps=array_identity(cache.steps[group]),
                centers=array_identity(cache.centers[group]),
                coarse=None,
            )
            assert fields == baseline["source"][group]
            cached.append(fields)
        current = (
            None
            if args.source_mode == "all"
            else CurrentSource(
                patches,
                mode=args.source_mode,
                inverse=args.row_mode,
                panels=codes.shape[-1] // 128,
                im2col_reserve_bytes=args.im2col_reserve_bytes,
                header_mode=args.header_mode,
            )
        )
        output, work, panels = receive(
            cache, codes, steps, bias, row_mode=args.row_mode, current_source=current
        )
        preparation_work = current.finish() if current is not None else None
        expected_case = (
            "local-zp8-local-w8-early"
            if args.row_mode == "early"
            else "local-zp8-local-w8-late-inverse"
        )
        expected = next(c for c in op["cases"] if c["case"] == expected_case)
        assert array_identity(output) == expected["output_identity"]
        expected_work = dict(expected["work"])
        if preparation_work is not None:
            for key in ("source_range_values", "source_division_values", "range_rows"):
                visits = (
                    codes.shape[-1] // 128
                    if (args.header_mode == "local" or key == "source_division_values")
                    else 1
                )
                assert preparation_work[key] == expected_work[key] * visits
                expected_work[key] = preparation_work[key]
        assert work == expected_work
        measured = metrics(output, reference)
        assert measured == expected["metrics"]
        reservation = current.reservation if current is not None else cache.reservation
        cache_bytes = (
            current.retained_bytes
            if current is not None
            else (cache.codes.nbytes + cache.steps.nbytes + cache.centers.nbytes)
        )
        row = dict(
            capture=op["capture"],
            layer=op["layer"],
            source_arrays=op["source_arrays"],
            source_arrays_sha256=op["source_arrays_sha256"],
            unchanged_source_headers_and_codes_verified=True,
            receiver_bits_work_and_metrics_verified=True,
            output_identity=array_identity(output),
            metrics=measured,
            source=cached,
            actual_compact_cache_bytes=cache_bytes,
            argument_reservation=reservation,
            current_source_preparation=preparation_work,
            offline_oracle_cache_bytes=cache.codes.nbytes
            + cache.steps.nbytes
            + cache.centers.nbytes,
            result_panels=panels,
            work=work,
            external_output_tensor_bytes=output.nbytes,
            weight_preparation=preparation,
        )
        report["operators"].append(row)
        save_report(destination / "report.json", report)
        print(
            json.dumps(
                dict(
                    capture=op["capture"],
                    layer=op["layer"],
                    argument_bytes=reservation["argument_reserved_bytes"],
                    result_bytes=max(r["result_reserved_bytes"] for r in panels),
                    source_cache_bytes=cache_bytes,
                    output_hash=row["output_identity"]["sha256"],
                )
            ),
            flush=True,
        )
        del cache, codes, steps, output, reference, current, patches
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
