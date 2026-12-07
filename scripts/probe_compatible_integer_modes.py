"""Replay all frozen source groups through compatible exact integer modes.

Every receiving output has an independent direct FP64 integer oracle. Those
extra products are offline validation, never deployed policy work. The three
executed mode counts are diagnostics, not a cheap online controller.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from compatible_integer_modes import execute, pack_basis, unpack_basis
from compatible_receiver_width import certify
from constrained_winograd_weights import G, containing_steps, round_filters
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_spatial_digit_quality import error_record
from producer_exact_winograd import reconcile_k
from producer_grid import quantize


ROOT = Path(__file__).resolve().parents[1]
MODES = ("direct", "one-axis", "winograd")
SOURCES = (
    "compatible_integer_modes.py",
    "compatible_receiver_width.py",
    "constrained_winograd_weights.py",
    "one_sided_post_precision.py",
    "producer_exact_winograd.py",
    "producer_grid.py",
    "producer_grid_winograd.py",
    "winograd_input_encoding.py",
    "frozen_spatial_inputs.py",
    "probe_spatial_digit_quality.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
)


def prepare_weights(weight):
    values = weight.astype(np.float64)
    transformed = G @ values @ G.T
    steps = containing_steps(np.abs(transformed).max((1, 2, 3)))
    repeated = np.repeat(steps, weight.shape[1])
    encoded = round_filters(weight.reshape(-1, 3, 3), repeated)
    u = encoded.transformed.reshape(*weight.shape[:2], 4, 4)
    q = encoded.spatial.reshape(weight.shape)
    basis = pack_basis(u)
    np.testing.assert_array_equal(unpack_basis(basis), u)
    return u, q, steps, encoded.statistics


def oracle(source, weights):
    """All integers/prefixes bounded well below2**53; independent dense dots."""
    target = np.empty((len(source), len(weights), 2, 2), np.int64)
    kernel = weights.reshape(len(weights), -1).astype(np.float64)
    for p in range(2):
        for r in range(2):
            patch = np.ascontiguousarray(source[:, :, p : p + 3, r : r + 3]).reshape(
                len(source), -1
            )
            value = patch.astype(np.float64) @ kernel.T
            assert np.all(value == np.rint(value))
            assert np.abs(value).max() < 2**34
            target[:, :, p, r] = value.astype(np.int64)
    return target


def assemble(values, regions):
    return (
        values.reshape(regions, 2, 2, values.shape[1], 2, 2)
        .transpose(0, 3, 1, 4, 2, 5)
        .reshape(regions, values.shape[1], 4, 4)
    )


def replay(patches, weight, bias, *, accumulator_bits=64):
    grid = quantize(torch.from_numpy(patches), spatial=1, group=128, bits=8)
    aligned = reconcile_k(grid.windows(0, 4 * len(patches), tile=2, padding=0))
    codes = aligned.codes.numpy()
    exponents = aligned.exponents.numpy()
    outputs = {
        key: np.zeros((4 * len(patches), len(weight), 2, 2), np.float32)
        for key in MODES
    }
    records = []
    certificates = {}
    for start in range(0, len(weight), 128):
        stop = min(start + 128, len(weight))
        for k, channel in enumerate(range(0, weight.shape[1], 256)):
            channels = min(256, weight.shape[1] - channel)
            source = codes[:, channel : channel + channels]
            if accumulator_bits == 32 and k not in certificates:
                certificates[k] = certify(source)
                if any(not all(c["safe32"]) for c in certificates[k]["modes"].values()):
                    raise ValueError(
                        "source-only certificate requires a wider receiver"
                    )
            u, q, steps, preparation = prepare_weights(
                weight[start:stop, channel : channel + channels]
            )
            reference = oracle(source, q)
            work = {}
            for mode in MODES:
                result = execute(source, u, mode, accumulator_bits=accumulator_bits)
                np.testing.assert_array_equal(result.output, reference)
                work[mode] = result.statistics
                scaled = np.ldexp(
                    result.output.astype(np.float32), exponents[:, k, None, None, None]
                )
                scaled = scaled * steps[None, :, None, None]
                target = outputs[mode][:, start:stop]
                if k == 0:
                    target[:] = scaled
                else:
                    np.add(target, scaled, out=target)
            records.append(
                dict(
                    output_start=start,
                    outputs=stop - start,
                    channel_start=channel,
                    channels=channels,
                    source_codes=array_identity(source),
                    source_exponents=array_identity(exponents[:, k]),
                    transformed_weights=array_identity(u),
                    spatial_weights=array_identity(q),
                    weight_steps=array_identity(steps),
                    integer_output_identity=array_identity(reference),
                    work=work,
                    preparation=preparation,
                    packed_basis_logical_bytes=9 * (stop - start) * channels,
                    expanded_weights_logical_bytes=16 * (stop - start) * channels,
                    basis_expansion_scalar_additions=14 * (stop - start) * channels,
                    integer_values_checked=int(reference.size),
                )
            )
    for key, value in outputs.items():
        if bias is not None:
            value += bias[None, :, None, None]
        outputs[key] = assemble(value, len(patches))
        assert np.isfinite(outputs[key]).all()
    for value in outputs.values():
        np.testing.assert_array_equal(value, outputs["direct"])
        np.testing.assert_array_equal(
            value.view(np.uint32), outputs["direct"].view(np.uint32)
        )
    return outputs, records, aligned.statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--parent",
        type=Path,
        help="require identical original unpacked operator/group outputs",
    )
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, *SOURCES))
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        work_report=str(args.work.resolve().relative_to(ROOT)),
        work_report_sha256=digest(args.work),
        operators=[],
        limitations=[
            "All48 frozen operators/two old sources, not complete neural trajectories or new inputs.",
            "Shared prepared approximate operator with exact integer reconstruction before FP32 scaling; target integer receiver/width support is proposed.",
            "Direct FP64 products are offline verification only and never select a deployed mode.",
            "Mode work is diagnostic: no controller, coordinate trailing-zero trimming or full source/weight/result bank schedule.",
            "Distinct bank bytes and issued vectors are logical padded action counts, not cycles or energy.",
            "Basis expansion uses14 adds/filter and requires ports/state; no free compressed-weight loading claim.",
            "Validation arrays exceed proposed deployed buffers; host storage does not prove local-memory feasibility.",
        ],
    )
    parent = None
    if args.parent is not None:
        parent = json.loads(args.parent.read_text())
        assert parent["status"] == "complete"
        assert parent["work_report_sha256"] == report["work_report_sha256"]
        report["parent_report"] = str(args.parent.resolve().relative_to(ROOT))
        report["parent_report_sha256"] = digest(args.parent)
    for identity, data, weight, bias in operators(ROOT, args.work):
        outputs, groups, source = replay(data["patches"], weight, bias)
        metrics, per_region = error_record(outputs["direct"], data["reference_fp64"])
        if parent is not None:
            old = parent["operators"][len(report["operators"])]
            assert all(old[k] == v for k, v in identity.items())
            assert old["metrics"] == metrics
            assert old["output_identity"] == array_identity(outputs["direct"])
            assert old["source"] == source and len(old["groups"]) == len(groups)
            for before, after in zip(old["groups"], groups):
                assert {k: v for k, v in before.items() if k != "work"} == {
                    k: v for k, v in after.items() if k != "work"
                }
        path = output / f"operator{len(report['operators']):03d}.npz"
        np.savez_compressed(path, region_sse=per_region)
        report["operators"].append(
            dict(
                **identity,
                weight_shape=list(weight.shape),
                source=source,
                groups=groups,
                metrics=metrics,
                output_identity=array_identity(outputs["direct"]),
                three_modes_word_identical=True,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {len(report['operators'])}: {identity['layer']}, all modes bit-identical",
            flush=True,
        )
    assert len(report["operators"]) == 48
    pooled = {}
    for capture in (0, 1):
        ops = [op for op in report["operators"] if op["capture"] == capture]
        sse = sum(op["metrics"]["sum_squared_error"] for op in ops)
        energy = sum(op["metrics"]["reference_squared_energy"] for op in ops)
        work = {
            mode: sum(
                g["work"][mode]["issued_vectors"] for op in ops for g in op["groups"]
            )
            for mode in MODES
        }
        pooled[str(capture)] = dict(
            sum_squared_error=sse,
            reference_squared_energy=energy,
            relative_l2=float(np.sqrt(sse / energy)),
            issued_vectors=work,
        )
    report.update(
        status="complete",
        pooled=pooled,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if parent is not None:
        assert len(parent["operators"]) == len(report["operators"])
        report["all_parent_integer_and_fp32_outputs_identical"] = True
    save_report(output / "report.json", report)
    print(json.dumps(pooled, indent=2), flush=True)


if __name__ == "__main__":
    main()
