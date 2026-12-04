"""Screen packet compression versus weight reprogramming on retained native data.

Fixed top-left crops of one native operand are not new full-model executions.
All byte capacities, scratch allocations, FP16 feedback and loop nests below
are counterfactual. No target cycles, energy or task accuracy are inferred.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest, scalar_metrics
from experiment_evidence import save_report, source_provenance
from shared_zero_cohorts import quantize
from spatial_cohort_capacity import CapacityContract, SourceLayout, plan
from spatial_energy_budget import select_energy_budget
from spatial_inverse_program import compile_inverse
from spatial_precision import haar, split_tiles
from spatial_source_packet import align64


ROOT = Path(__file__).resolve().parents[1]
CAPACITIES = (524288, 1048576, 1572864, 2097152, 3145728)
DIRECT_BITS = (8, 7, 6, 5, 4)


def workspace(channels, widths=None, *, order="fixed"):
    """Chosen live reservations, not minimum RTL area or measured memory usage.

    Both paths have two FP32 K256/B4 working tiles. Adaptive paths additionally
    retain one full-K fine8 tile and its exponents until all-K mode admission,
    three uint64 statistics per coefficient row/group, and a single key bank.
    Receiver scratch is charged to result storage: two output tiles for direct
    paths or two conservative inverse register allocations for adaptive paths.
    """
    group_tiles = 2 * 16 * 256 * 4
    if widths is None:
        return dict(
            encoder=group_tiles,
            receiver=2 * 16 * 128 * 4,
            fine_code_staging=0,
            statistic_state=0,
            order_key_bank=0,
        )
    groups = channels // 256
    fine = 16 * channels + 16 * groups * 2
    statistics = 3 * 16 * groups * 8 + 16 * 8 * 2 + 8 + 4
    keys = 16 * (9 if order == "ascending" else 2) if order != "fixed" else 0
    # Fixed all-active bound, not an oracle maximum over future input masks.
    registers = compile_inverse(4, (1 << 16) - 1, True).register_upper_bound
    return dict(
        encoder=align64(group_tiles + fine + statistics + keys),
        receiver=2 * max(16, registers) * 128 * 4,
        fine_code_staging=fine,
        statistic_state=statistics,
        order_key_bank=keys,
    )


def capacity_sweep(source, scratch):
    rows = []
    for argument in CAPACITIES:
        for result in CAPACITIES:
            for state_bytes in (4, 2):
                for residency in ("one-group", "all-groups"):
                    contract = CapacityContract(
                        argument,
                        result,
                        scratch["encoder"],
                        scratch["receiver"],
                        state_bytes,
                        residency,
                    )
                    rows.append(
                        dict(contract=asdict(contract), **plan(source, contract))
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--crop-sizes", nargs="+", type=int, default=[64, 72, 80, 88, 96]
    )
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_cohort_capacity.py",
            "spatial_source_packet.py",
            "spatial_energy_budget.py",
            "bounded_row_order.py",
            "integer_packet_budget.py",
            "shared_zero_cohorts.py",
            "spatial_precision.py",
            "spatial_inverse_program.py",
            "linear_pair_storage.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    capture = args.capture.resolve()
    capture.relative_to(ROOT)
    parent = json.loads(capture.read_text())
    if parent["status"] != "complete" or len(parent["calls"]) != 1:
        raise ValueError("a complete single native receiver capture required")
    call = parent["calls"][0]
    path = (ROOT / call["arrays"]).resolve()
    path.relative_to(ROOT)
    if digest(path) != call["arrays_sha256"]:
        raise ValueError("native source digest changed")
    _, height, width, channels = call["source_shape"]
    if call["matrix_shape"][2] != 128 or channels % 256:
        raise ValueError(
            "a complete K256 source and captured valid N128 panel required"
        )
    with np.load(path, allow_pickle=False) as data:
        source = data["source"].reshape(height, width, channels)
    if not args.crop_sizes or len(set(args.crop_sizes)) != len(args.crop_sizes):
        raise ValueError("distinct nonempty crop sizes required")
    if any(
        size < 4 or size % 4 or size > min(height, width) for size in args.crop_sizes
    ):
        raise ValueError("complete B4 crops contained in native source required")
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    observations, stored = [], {}
    for size in args.crop_sizes:
        crop = source[:size, :size].copy()
        blocks, _, _ = split_tiles(crop, 4)
        tile_count = len(blocks)
        for bits in DIRECT_BITS:
            codes, exponents = quantize(blocks.reshape(-1, channels), bits)
            restored = np.ldexp(
                codes.reshape(-1, channels // 256, 256).astype(np.float32),
                exponents[..., None],
            ).reshape(blocks.shape)
            layout = SourceLayout(channels, tile_count, direct_bits=bits)
            scratch = workspace(channels)
            observations.append(
                dict(
                    crop_size=size,
                    case=f"direct-pot{bits}",
                    source_identity=array_identity(crop),
                    source_error=scalar_metrics(restored, blocks),
                    matrix_rows=size**2,
                    scratch=scratch,
                    capacity_cases=capacity_sweep(layout, scratch),
                )
            )
        for tolerance in (4, 6):
            for order in ("fixed", "ascending", "leading-bit"):
                selected = select_energy_budget(
                    blocks, tolerance_bits=tolerance, drop_order=order
                )
                case = f"haar-t{tolerance}-{order}"
                prefix = f"h{size}.{case}"
                for key, value in (
                    ("widths", selected.widths),
                    ("upper_error", selected.upper_error),
                    ("lower_norm", selected.lower_norm),
                    ("unit_exponent", selected.unit_exponent),
                    ("omission_upper", selected.omission_upper),
                    ("drop_indices", selected.drop_indices),
                ):
                    stored[f"{prefix}.{key}"] = value
                layout = SourceLayout.spatial(channels, selected.widths)
                scratch = workspace(channels, selected.widths, order=order)
                observations.append(
                    dict(
                        crop_size=size,
                        case=case,
                        source_identity=array_identity(crop),
                        source_error=scalar_metrics(
                            haar(selected.values, inverse=True), blocks
                        ),
                        coefficient_budget_reference="current fine8 Haar coefficients",
                        tolerance_bits=tolerance,
                        matrix_rows=int(np.count_nonzero(selected.widths)),
                        source_square_values=selected.squares_observed,
                        source_transform_scalar_adds=40 * tile_count * channels,
                        ordering=selected.ordering,
                        mode_counts={
                            str(bits): int(np.count_nonzero(selected.widths == bits))
                            for bits in (0, 4, 6, 8)
                        },
                        packet_lengths=list(layout.packet_lengths),
                        scratch=scratch,
                        capacity_cases=capacity_sweep(layout, scratch),
                    )
                )
                print(
                    size, case, "retained", observations[-1]["matrix_rows"], flush=True
                )
    arrays = args.output / "modes.npz"
    np.savez_compressed(arrays, **stored)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            capture_report=str(capture.relative_to(ROOT)),
            capture_report_sha256=digest(capture),
            native_arrays=call["arrays"],
            native_arrays_sha256=call["arrays_sha256"],
            arrays=str(arrays.relative_to(ROOT)),
            arrays_sha256=digest(arrays),
            settings=dict(
                crop_sizes=args.crop_sizes,
                crop_origin=[0, 0],
                channels=channels,
                N_panel=128,
                K_block=256,
                capacities_bytes=list(CAPACITIES),
                direct_bits=list(DIRECT_BITS),
                cohort_order="native B4 tiles in row-major tile order",
                final_output="FP32 streamed to backing after each inverse/direct tile",
                state16="counterfactual FP16 feedback; numerical impact not executed",
                producer_barrier="source already exists; no GRN/fusion readiness bypass",
                source_mode_readiness="all K groups arrive before adaptive packet mode emission",
                scratch_contract="two live FP32 source groups; adaptive full-K fine8 and statistics; two receiver contexts",
                weight_context="one active K256/N128 INT8 block, shared per-block POT exponent",
            ),
            limitations=[
                "One retained operand and fixed crops, not independent samples or full-model high-resolution quality",
                "No receiver multiplication, packed whole-model execution or target energy/timing measurement",
                "Packet lengths use previously checked codec formulas; all cropped source packets were not serialized here",
                "Dense M-indexed partial state is reserved even for omitted coefficient rows",
                "Final FP32 output must drain to backing; a fully retained output needs another capacity contract",
                "Neither bank/port service nor encoder work latency/energy is priced; scratch is a chosen allocation",
                "All-K cohort retention is one mapping, not a lower bound against all legal schedules",
                "State16 is a strong storage control only; its task quality is unmeasured here",
            ],
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            observations=observations,
        ),
    )


if __name__ == "__main__":
    main()
