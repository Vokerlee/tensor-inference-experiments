"""Complete frozen-operator quality and FP32-retirement controls for digit F2.

All captured rows/output channels are evaluated, not a few output witnesses.
This changes isolated frozen operators, not a complete network trajectory.
CPU SGEMM supplies exact bounded INT8 dots; an independent dense FP64 integer
convolution checks every group output. No CPU timing is target hardware time.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource

import numpy as np
from safetensors import safe_open

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from probe_spatial_affine_winograd import windows
from regional_int8_quantization import ENCODINGS, encode_rows
from spatial_digit_execution import assemble_tiles, direct_partials, evaluate, prepare


ROOT = Path(__file__).resolve().parents[1]
LEGACY = (
    "f2-bf16-output",
    "f4-bf16-output",
    "f2-pot-output",
    "f2-linear-output",
    "f4-pot-output",
    "f4-linear-output",
)


def dense_integer_control(source, weights):
    """Independent direct spatial indexing and FP64 dot; no digit implementation.

    At most9*256 symmetric INT8 products sum to a magnitude below2**53, so
    all products and partial sums are exact integers in ordinary binary64.
    """
    out = np.empty((len(source), len(weights), 2, 2), np.int32)
    kernel = weights.astype(np.float64)
    for y in range(2):
        for x in range(2):
            value = np.einsum(
                "mcuv,ncuv->mn",
                source[:, :, y : y + 3, x : x + 3].astype(np.float64),
                kernel,
                optimize=True,
            )
            assert np.equal(value, np.rint(value)).all()
            assert np.abs(value).max(initial=0) <= 9 * 127**2 * source.shape[1]
            out[:, :, y, x] = value.astype(np.int32)
    return out


def scale_group(integer, source_exponent, weight_exponent):
    exponent = (
        source_exponent[:, None, None, None] + weight_exponent[None, :, None, None]
    )
    result = np.ldexp(integer.astype(np.float32), exponent)
    assert result.dtype == np.float32 and np.isfinite(result).all()
    return result


def scale_steps(integer, source_steps, weight_steps):
    """Two declared FP32 multiplications; do not pre-round the product of steps."""
    result = integer.astype(np.float32) * source_steps[:, None, None, None]
    result = result * weight_steps[None, :, None, None]
    assert result.dtype == np.float32 and np.isfinite(result).all()
    return result


def error_record(values, reference):
    error = values.astype(np.float64) - reference.astype(np.float64)
    error_by_region = np.square(error).sum((1, 2, 3))
    energy_by_region = np.square(reference.astype(np.float64)).sum((1, 2, 3))
    sse = float(error_by_region.sum())
    energy = float(energy_by_region.sum())
    return (
        dict(
            sum_squared_error=sse,
            reference_squared_energy=energy,
            relative_l2=float(np.sqrt(sse / energy)) if energy else None,
            rmse=float(np.sqrt(sse / values.size)),
            maximum_absolute_error=float(np.abs(error).max(initial=0)),
            output_values=values.size,
        ),
        error_by_region,
    )


def aggregate_cost(costs):
    keys = (
        "direct_vectors",
        "issued_vectors",
        "saved_vectors",
        "fast_rows",
        "fallback_rows",
        "fallback_vectors",
        "source_offset_vector_multiplications",
        "source_offset_physical_scalar_lanes",
        "fast_inverse_physical_scalar_additions",
        "prepared_weight_digit_bank_bytes",
        "direct_weight_live_code_bytes",
    )
    result = {key: sum(row[key] for row in costs) for key in keys}
    result["digit_pair_vectors"] = np.sum(
        [r["digit_pair_vectors"] for r in costs], axis=0
    ).tolist()
    return result


def execute_operator(
    patches,
    weights,
    bias,
    work_rows,
    modes,
    *,
    source_encoding="pot",
    weight_encoding="pot",
):
    regions, channels = patches.shape[:2]
    outputs = len(weights)
    groups = (channels + 255) // 256
    rows = regions * 4
    integers = np.empty((groups, rows, outputs, 2, 2), np.int32)
    source_exponents = (
        np.empty((groups, regions), np.int32) if source_encoding == "pot" else None
    )
    weight_exponents = (
        np.empty((groups, outputs), np.int32) if weight_encoding == "pot" else None
    )
    source_steps = np.empty((groups, regions), np.float32)
    weight_steps = np.empty((groups, outputs), np.float32)
    shared_pot = source_encoding == weight_encoding == "pot"
    candidate = np.zeros((rows, outputs, 2, 2), np.float32)
    partial_control = np.zeros_like(candidate)
    execution = []
    for group, start in enumerate(range(0, channels, 256)):
        encoded_source = encode_rows(patches[:, start : start + 256], source_encoding)
        encoded_weight = encode_rows(weights[:, start : start + 256], weight_encoding)
        source, se = encoded_source.codes, encoded_source.exponents
        wc, we = encoded_weight.codes, encoded_weight.exponents
        tile_source = windows(source)
        tile_se = np.repeat(se, 4) if se is not None else None
        tile_steps = np.repeat(encoded_source.steps, 4)
        if source_exponents is not None:
            source_exponents[group] = se
        if weight_exponents is not None:
            weight_exponents[group] = we
        source_steps[group] = encoded_source.steps
        weight_steps[group] = encoded_weight.steps

        def retire(values, first=0, last=outputs):
            if shared_pot:
                return scale_group(values, tile_se, we[first:last])
            return scale_steps(values, tile_steps, encoded_weight.steps[first:last])

        stats = {mode: [] for mode in modes}
        for first in range(0, outputs, 128):
            last = min(outputs, first + 128)
            current_weights = wc[first:last]
            prepared = prepare(current_weights)
            control = dense_integer_control(tile_source, current_weights)
            for mode in modes:
                actual, cost = evaluate(tile_source, prepared, source_mode=mode)
                np.testing.assert_array_equal(actual, control)
                cost.update(
                    prepared_weight_digit_bank_bytes=int(prepared.presence.sum())
                    * 256
                    * 128,
                    direct_weight_live_code_bytes=current_weights.size,
                )
                stats[mode].append(cost)
                if mode == modes[0]:
                    integers[group, :, first:last] = actual
            # A separate declared physical-partial graph; all its extra dots
            # are validation work and are not credited to the deployed selector.
            for part, _ in direct_partials(tile_source, current_weights):
                partial_control[:, first:last] += retire(part, first, last)
        candidate += retire(integers[group])
        for mode, costs in stats.items():
            cost = aggregate_cost(costs)
            if shared_pot:
                expected = next(
                    r
                    for r in work_rows
                    if r["group"] == group
                    and r["factored_endpoints"]
                    and r["source_mode"] == mode
                    and r["weight_mode"] == "none"
                )
                assert (
                    array_identity(source) == expected["source_code_identity"]
                    and array_identity(wc) == expected["weight_code_identity"]
                )
                assert (
                    array_identity(se) == expected["source_exponent_identity"]
                    and array_identity(we) == expected["weight_exponent_identity"]
                )
                assert (
                    cost["issued_vectors"]
                    == expected["selected_core_and_fallback_vectors"]
                )
                assert (
                    cost["direct_vectors"] == expected["direct_vectors"]
                    and cost["fast_rows"] == expected["selected_tile_panels"]
                )
                assert (
                    np.array(cost["digit_pair_vectors"]).ravel().tolist()
                    == expected["low_low_low_high_high_low_high_high_selected_vectors"]
                )
            execution.append(
                dict(
                    group=group,
                    source_mode=mode,
                    **cost,
                    integer_values_checked=rows * outputs * 4,
                    integer_output_identity=array_identity(integers[group]),
                    source_code_identity=array_identity(source),
                    weight_code_identity=array_identity(wc),
                    source_step_identity=array_identity(encoded_source.steps),
                    weight_step_identity=array_identity(encoded_weight.steps),
                    source_minimum_step_clamped_groups=encoded_source.minimum_step_clamped_groups,
                    weight_minimum_step_clamped_groups=encoded_weight.minimum_step_clamped_groups,
                    parent_pot_work_matched=shared_pot,
                    group_retirement_fp32_multiplications=(
                        0 if shared_pot else 2 * rows * outputs * 4
                    ),
                    group_retirement_power2_scales=(
                        rows * outputs * 4 if shared_pot else 0
                    ),
                )
            )
    candidate = assemble_tiles(candidate, regions)
    partial_control = assemble_tiles(partial_control, regions)
    if bias is not None:
        candidate += bias[None, :, None, None]
        partial_control += bias[None, :, None, None]
    arrays = dict(
        integer_group_outputs=integers,
        source_steps=source_steps,
        weight_steps=weight_steps,
        group_retired_fp32=candidate,
        direct_partial_fp32=partial_control,
    )
    if source_exponents is not None:
        arrays["source_exponents"] = source_exponents
    if weight_exponents is not None:
        arrays["weight_exponents"] = weight_exponents
    return execution, arrays


def run(args):
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_digit_execution.py",
            "spatial_affine_winograd.py",
            "probe_spatial_affine_winograd.py",
            "regional_int8_quantization.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    work = json.loads(args.source.read_text())
    assert (
        work["status"] == "complete"
        and work["activation_bits"] == work["weight_bits"] == 8
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        source_modes=args.modes,
        canonical_mode=args.modes[0],
        quantization_contract=dict(
            source_encoding=args.source_encoding,
            weight_encoding=args.weight_encoding,
            linear="FP32 current absmax/127, zero step1, positive underflow step clamped to least positive FP32 subnormal, FP32 division and nearest-even codes; no clipping or calibration",
            retirement="POT/POT uses ldexp of summed exponents; any linear operand uses FP32(integer)*source_step then *weight_step",
        ),
        operators=[],
        packages={
            name: importlib.metadata.version(name)
            for name in ("numpy", "torch", "safetensors")
        },
        retirement_contract=dict(
            integer_group="Reconstruct/inverse in INT32, convert toFP32 once per channel group, apply declared scales, add groups in ascending channel order, bias last",
            direct_partial="Start atFP32 zero; visit channel groups then packed physicalK chunks in ascending order, scale each exact partial and add inFP32; bias last",
        ),
        limitations=[
            "Frozen native inputs: not full modified-network feedback or generative task-quality evidence",
            "Regional A8/W8 POT/linear operand scales are explicit; only POT/POT matches old work-probe codes/masks; post-transform controls use different quantizers",
            "Ordinary IEEE binary32/64 dot semantics are declared CPU reference contracts, not assumed custom or analog device arithmetic",
            "INT32 reconstruction is exact per group; FP32 retirement/cross-group accumulation and native BF16 fidelity are separate comparisons",
            "Extra dense direct and physical-partial dots are validation only, not runtime decision cost",
            "Transforms, quantization, weight banks, ports, compaction/setup and energy require a separate finite-resource evaluation",
        ],
    )
    save_report(args.output / "report.json", report)
    for ci, parent in enumerate(work["captures"]):
        path = ROOT / parent["report"]
        assert digest(path) == parent["sha256"]
        capture = json.loads(path.read_text())
        ck = parent["checkpoint"]
        folder = local_checkpoint(ck["repository"], ck["revision"])
        wp = folder / "vae/diffusion_pytorch_model.safetensors"
        assert (
            digest(wp) == ck["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
        )
        with safe_open(wp, framework="pt", device="cpu") as archive:
            for operator in [r for r in work["operators"] if r["capture"] == ci]:
                original = next(
                    r for r in capture["operators"] if r["layer"] == operator["layer"]
                )
                source_path = path.parent / original["arrays"]
                assert (
                    digest(source_path)
                    == original["arrays_sha256"]
                    == operator["source_arrays_sha256"]
                )
                prefix = "decoder." + operator["layer"]
                weights = (
                    archive.get_tensor(prefix + ".weight").bfloat16().float().numpy()
                )
                assert (
                    hashlib.sha256(weights.tobytes()).hexdigest()
                    == original["weight_fp32_sha256"]
                )
                bias = None
                if original["bias_fp32_sha256"] is not None:
                    bias = (
                        archive.get_tensor(prefix + ".bias").bfloat16().float().numpy()
                    )
                    assert (
                        hashlib.sha256(bias.tobytes()).hexdigest()
                        == original["bias_fp32_sha256"]
                    )
                with np.load(source_path, allow_pickle=False) as data:
                    execution, arrays = execute_operator(
                        data["patches"],
                        weights,
                        bias,
                        operator["rows"],
                        args.modes,
                        source_encoding=args.source_encoding,
                        weight_encoding=args.weight_encoding,
                    )
                    reference = data["reference_fp64"]
                    metrics = []
                    arrays["reference_region_squared_energy"] = np.square(
                        reference
                    ).sum((1, 2, 3))
                    for name, values in [
                        (key, arrays[key])
                        for key in ("group_retired_fp32", "direct_partial_fp32")
                    ] + [(key, data[key]) for key in LEGACY]:
                        current, error = error_record(values, reference)
                        arrays[name + "-region_squared_error"] = error
                        metrics.append(dict(case=name, **current))
                    difference = arrays["group_retired_fp32"].astype(
                        np.float64
                    ) - arrays["direct_partial_fp32"].astype(np.float64)
                target = (
                    args.output
                    / f"capture{ci}-operator{len(report['operators']):03d}.npz"
                )
                np.savez_compressed(target, **arrays)
                report["operators"].append(
                    dict(
                        capture=ci,
                        layer=operator["layer"],
                        source_shape=original["patch_shape"],
                        output_shape=list(reference.shape),
                        source_arrays_sha256=original["arrays_sha256"],
                        weight_fp32_sha256=original["weight_fp32_sha256"],
                        bias_fp32_sha256=original["bias_fp32_sha256"],
                        execution=execution,
                        metrics=metrics,
                        integer_vs_partial_fp32=dict(
                            byte_identical=(
                                arrays["group_retired_fp32"].tobytes()
                                == arrays["direct_partial_fp32"].tobytes()
                            ),
                            different_values=int(np.count_nonzero(difference)),
                            maximum_absolute_difference=float(
                                np.abs(difference).max(initial=0)
                            ),
                            sum_squared_difference=float(np.square(difference).sum()),
                        ),
                        arrays=str(target.relative_to(ROOT)),
                        arrays_sha256=digest(target),
                    )
                )
                save_report(args.output / "report.json", report)
                print(
                    ci,
                    operator["layer"],
                    "all output channels / integer groups / quality checked",
                    flush=True,
                )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["none", "dc", "planes"],
        default=["none", "dc", "planes"],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-encoding", choices=ENCODINGS, default="pot")
    parser.add_argument("--weight-encoding", choices=ENCODINGS, default="pot")
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("unique source modes required")
    try:
        run(args)
    except Exception as error:
        path = args.output / "report.json"
        if path.is_file():
            report = json.loads(path.read_text())
            report.update(status="failed", failure=repr(error))
            save_report(path, report)
        raise


if __name__ == "__main__":
    main()
