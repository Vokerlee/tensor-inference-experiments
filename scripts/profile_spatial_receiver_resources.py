"""Bounded operation, constructive-schedule and real inverse-value controls.

All100 saved input modes price work; one explicitly selected input supplies
receiver schedules. Service ticks are counterfactual, not hardware cycles.
Only one existing local source supplies actual product/inverse values.
"""

import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from spatial_inverse_program import compile_inverse, evaluate
from spatial_inverse_schedule import Contract, receiver
from spatial_inverse_schedule_audit import audit
from spatial_precision import haar
from profile_spatial_source_packets import validate_wire_policy


ROOT = Path(__file__).resolve().parents[1]


def open_arrays(path, expected):
    path = path.resolve()
    path.relative_to(ROOT)
    if digest(path) != expected:
        raise ValueError("parent array digest changed")
    return np.load(path, allow_pickle=False)


def row_masks(widths):
    return [sum(int(bit) << i for i, bit in enumerate(row > 0)) for row in widths]


def inverse_costs(widths, size):
    """Independent local-cell cost formula, protected LL, no cross-cell CSE."""
    if widths.size == 0:
        return 0, 0
    if not np.all(widths[:, 0] > 0):
        raise ValueError("protected LL row required by the local-cell formula")
    indices = []
    for level in range(1, size.bit_length()):
        half = (1 << level) // 2
        for i in range(half):
            for j in range(half):
                indices.append(
                    (
                        i * size + j + half,
                        (i + half) * size + j,
                        (i + half) * size + j + half,
                    )
                )
    counts = (widths[:, indices] > 0).sum(2)
    return int(np.array([0, 2, 6, 8])[counts].sum()), int(
        np.array([1, 2, 4, 4])[counts].sum()
    )


def work(call, widths, size, inverse, *, folded=False):
    h, w, k, n = call["shape"]
    m, groups, panels = h * w, (k + 255) // 256, (n + 127) // 128
    retained = int(np.count_nonzero(widths)) + call["direct_edge_rows"]
    adds, halves = inverse_costs(widths, size) if inverse else (0, 0)
    if folded:
        halves = 0
    return dict(
        dense_matrix_vector_issues=m * groups * panels,
        retained_matrix_vector_issues=retained * groups * panels,
        dense_fused_partial_bias_uops=(groups + 1) * m * panels,
        retained_fused_partial_bias_uops=(groups * retained + m) * panels,
        dense_separate_partial_bias_uops=2 * groups * m * panels,
        retained_separate_partial_bias_uops=((2 * groups - 1) * retained + m) * panels,
        inverse_add_uops=adds * panels,
        inverse_half_uops=halves * panels,
        full_inverse_add_uops=(
            ((size**2 - 1) // 3) * 8 * len(widths) * panels if inverse else 0
        ),
        full_inverse_half_uops=(
            ((size**2 - 1) // 3) * 4 * len(widths) * panels
            if inverse and not folded
            else 0
        ),
        source_order_comparators=call.get("source_order_comparators", 0),
        source_order_key_tag_bit_inventory=(
            call.get("source_order_comparators", 0)
            * (
                call.get("source_order_key_bits", 0)
                + call.get("source_order_tag_bits", 0)
            )
        ),
        source_order_leading_bit_values=call.get("source_order_leading_bit_values", 0),
        source_drop_admissions=call.get("source_drop_admissions", 0),
        source_integer_square_values=call.get("integer_square_values", 0),
        source_transform_scalar_adds=call["source_transform_adds"],
        **{
            key: call.get(key, 0)
            for key in (
                "source_price_evaluations",
                "source_mode_score_comparisons",
                "source_mode_score_adds",
                "source_mode_error_shifts",
                "source_mode_cost_shifts",
                "source_budget_reduce_adds",
                "source_boundary_admissions",
            )
        },
    )


def inverse_values(packet_report, campaign, campaign_path, output):
    parent = json.loads(packet_report.read_text())
    native = parent["native_roundtrip"]
    with open_arrays(ROOT / native["arrays"], native["arrays_sha256"]) as data:
        source, widths = data["expected_coefficients"], data["widths"]
    weight = campaign["weights"]
    weight_path = campaign_path.parent / weight["arrays"]
    layer = "stages.1.blocks.0.mlp.fc2"
    with open_arrays(weight_path, weight["arrays_sha256"]) as data:
        values = (
            data[layer + ".codes"].astype(np.float32)
            * data[layer + ".steps"][..., None]
        )
        matrix = values.reshape(values.shape[0], -1)[:128, : source.shape[-1]]
    flat = source.reshape(-1, source.shape[-1])
    active = widths.ravel() > 0
    products = np.zeros((len(flat), 128), np.float32)
    products[active] = flat[active] @ matrix.T
    coefficients = products.reshape(len(source), 4, 4, 128)
    dense = haar(coefficients, inverse=True)
    sparse = np.stack(
        [
            evaluate(compile_inverse(4, mask), values)
            for mask, values in zip(row_masks(widths), coefficients, strict=True)
        ]
    )
    np.testing.assert_array_equal(sparse, dense)
    differences = sparse.view(np.uint32) != dense.view(np.uint32)
    assert not np.any(differences & ((sparse != 0) | (dense != 0)))
    path = output / "inverse-values.npz"
    np.savez_compressed(
        path, coefficient_products=coefficients, sparse_inverse=sparse, widths=widths
    )
    return dict(
        parent_report=str(packet_report.relative_to(ROOT)),
        parent_report_sha256=digest(packet_report),
        weights_sha256=weight["arrays_sha256"],
        layer=layer,
        arrays=str(path.relative_to(ROOT)),
        arrays_sha256=digest(path),
        dense_identity=array_identity(dense),
        sparse_identity=array_identity(sparse),
        checked_values=sparse.size,
        zero_sign_changes=int(differences.sum()),
        scope="One captured source, reconstructed W8, first valid N128 panel, before bias; products computed once, not full-model quality",
    )


def folded_integer_values(packet_report, campaign, campaign_path, output):
    """Paired grouped integer operator; existing codes, scales and decisions."""
    import torch
    from cpu_int8_matrix import prepare_weights
    from spatial_precision_torch import integer_coefficients

    torch.set_num_threads(2)
    parent = json.loads(packet_report.read_text())
    native = parent["native_roundtrip"]
    with open_arrays(ROOT / native["arrays"], native["arrays_sha256"]) as data:
        codes, exponents, widths = (
            data["fine_codes"],
            data["fine_exponents"],
            data["widths"],
        )
    layer = "stages.1.blocks.0.mlp.fc2"
    weight = campaign["weights"]
    with open_arrays(
        campaign_path.parent / weight["arrays"], weight["arrays_sha256"]
    ) as data:
        weights = prepare_weights(
            data[layer + ".codes"][:128], data[layer + ".steps"][:128]
        )
    products, outputs = {}, {}
    for folded in (False, True):
        name = "folded" if folded else "explicit"
        coefficients = integer_coefficients(
            codes, exponents, widths, weights, size=4, folded=folded
        )
        products[name] = coefficients
        outputs[name] = np.stack(
            [
                evaluate(compile_inverse(4, mask, folded), values, require_normal=True)
                for mask, values in zip(row_masks(widths), coefficients, strict=True)
            ]
        )
    np.testing.assert_array_equal(outputs["explicit"], outputs["folded"])
    differences = outputs["explicit"].view(np.uint32) != outputs["folded"].view(
        np.uint32
    )
    assert not np.any(
        differences & ((outputs["explicit"] != 0) | (outputs["folded"] != 0))
    )
    path = output / "inverse-values.npz"
    np.savez_compressed(
        path,
        widths=widths,
        **{name + "_products": value for name, value in products.items()},
        **{name + "_inverse": value for name, value in outputs.items()},
    )
    return dict(
        parent_report=str(packet_report.relative_to(ROOT)),
        parent_report_sha256=digest(packet_report),
        weights_sha256=weight["arrays_sha256"],
        layer=layer,
        arrays=str(path.relative_to(ROOT)),
        arrays_sha256=digest(path),
        explicit_identity=array_identity(outputs["explicit"]),
        folded_identity=array_identity(outputs["folded"]),
        checked_values=outputs["folded"].size,
        zero_sign_changes=int(differences.sum()),
        torch=torch.__version__,
        normal_domain_checks=True,
        scope="One captured source, same W8/current source codes, ordered K256 INT32-to-FP32 rescaling; before bias, not full-model quality or universal FP32 identity",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--packet-evidence", type=Path, required=True)
    parser.add_argument("--input-index", type=int, default=0)
    parser.add_argument("--product-latencies", type=int, nargs="+", default=[0, 128])
    parser.add_argument("--inverse-lanes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--inverse-latencies", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--buffers", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--normalization-folded", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_inverse_program.py",
            "spatial_inverse_schedule.py",
            "spatial_inverse_schedule_audit.py",
            "spatial_precision.py",
            "spatial_precision_torch.py",
            "spatial_energy_budget.py",
            "spatial_joint_modes.py",
            "profile_spatial_source_packets.py",
            "bounded_row_order.py",
            "spatial_source_packet.py",
            "cpu_int8_matrix.py",
            "integer_packet_budget.py",
            "integer_precision_budget.py",
            "linear_pair_storage.py",
            "shared_zero_cohorts.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.campaign, args.packet_evidence = (
        args.campaign.resolve(),
        args.packet_evidence.resolve(),
    )
    campaign = json.loads(args.campaign.read_text())
    if campaign["status"] != "complete" or not 0 <= args.input_index < len(
        campaign["dataset"]["manifest"]
    ):
        parser.error("complete campaign and in-range selected input required")
    packet_parent = json.loads(args.packet_evidence.read_text())
    if packet_parent["saved_mode_costs"]["parent_report_sha256"] != digest(
        args.campaign
    ):
        parser.error("packet ledger must reference the same model campaign")
    native_policy = validate_wire_policy(campaign, packet_parent["native_roundtrip"])
    if native_policy["case"].startswith("identity"):
        parser.error("the local inverse numerical witness requires a Haar case")
    configurations = [
        Contract(product_latency=p, inverse_lanes=l, inverse_latency=d, buffers=b)
        for p, l, d, b in itertools.product(
            args.product_latencies,
            args.inverse_lanes,
            args.inverse_latencies,
            args.buffers,
        )
    ]
    if len(configurations) > 48:
        parser.error("bounded sweep of at most48 contracts required")
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    numerical_oracle = (
        folded_integer_values if args.normalization_folded else inverse_values
    )
    numerical = numerical_oracle(
        args.packet_evidence, campaign, args.campaign, args.output
    )
    summaries, schedules, witnesses = [], [], []
    checked_packets = checked_operations = 0
    for case in campaign["cases"]:
        if "energy-t" not in case["case"]:
            continue
        inverse = not case["case"].startswith("identity")
        records = []
        with open_arrays(ROOT / case["arrays"], case["arrays_sha256"]) as arrays:
            for call in case["calls"]:
                widths = arrays[call["trace_prefix"] + "-widths"]
                record = dict(
                    layer=call["layer"],
                    input_index=call["input_index"],
                    **work(
                        call,
                        widths,
                        campaign["settings"]["tile_size"],
                        inverse,
                        folded=args.normalization_folded,
                    ),
                )
                records.append(record)
                if call["input_index"] != args.input_index:
                    continue
                for contract in configurations:
                    schedule = receiver(
                        row_masks(widths),
                        size=campaign["settings"]["tile_size"],
                        edge_rows=call["direct_edge_rows"],
                        groups=(call["shape"][2] + 255) // 256,
                        contract=contract,
                        inverse=inverse,
                        trace=True,
                        fold_normalization=args.normalization_folded,
                    )
                    checked = audit(
                        schedule,
                        contract,
                        inverse=inverse,
                        fold_normalization=args.normalization_folded,
                    )
                    checked_packets += checked["checked_packets"]
                    checked_operations += checked["checked_operations"]
                    if (
                        case["case"] == "energy-t4"
                        and contract == Contract()
                        and call["layer"]
                        in (
                            campaign["settings"]["selected_layers"][0],
                            campaign["settings"]["selected_layers"][-1],
                        )
                    ):
                        witnesses.append(
                            dict(
                                case=case["case"],
                                layer=call["layer"],
                                contract=asdict(contract),
                                schedule=schedule,
                            )
                        )
                    compact = {
                        key: value
                        for key, value in schedule.items()
                        if key != "packets"
                    }
                    schedules.append(
                        dict(
                            case=case["case"],
                            layer=call["layer"],
                            input_index=args.input_index,
                            N_panels=(call["shape"][3] + 127) // 128,
                            contract=asdict(contract),
                            **compact,
                        )
                    )
        sums = {
            key: sum(record[key] for record in records)
            for key in records[0]
            if key not in ("layer", "input_index")
        }
        summaries.append(
            dict(
                case=case["case"],
                inherited_metrics=case["metrics"],
                totals=sums,
                calls=records,
            )
        )
        print(case["case"], sums, flush=True)
    witness_path = args.output / "schedule-witnesses.json"
    save_report(witness_path, dict(status="complete", witnesses=witnesses))
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent_report=str(args.campaign.relative_to(ROOT)),
            parent_report_sha256=digest(args.campaign),
            settings=dict(
                selected_schedule_input=args.input_index,
                contracts=[asdict(c) for c in configurations],
                panel_width=128,
                result_vector_bytes=512,
                normalization_folded=args.normalization_folded,
                source_drop_order=campaign["settings"].get("drop_order", "fixed"),
                source_energy_allocator=campaign["settings"].get(
                    "energy_allocator", "admission"
                ),
                source_row_penalty_bytes=campaign["settings"].get(
                    "row_penalty_bytes", 0
                ),
                native_wire_policy=native_policy,
            ),
            numerical=numerical,
            all_input_work=summaries,
            selected_input_schedules=schedules,
            audit=dict(
                schedules=len(schedules),
                checked_packets=checked_packets,
                checked_operations=checked_operations,
            ),
            witness_file=str(witness_path.relative_to(ROOT)),
            witness_sha256=digest(witness_path),
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Known sparse inverse/CSE mechanisms, not a novelty or hardware implementation claim",
                "All-input work counts are distinct from the single-input constructive schedules and one-source numerical witness",
                "Abstract vector-service ticks are NOT measured or predicted target hardware cycles",
                "Prepared operands, independent one-vector matrix/read/write resources and fixed partial pipeline are assumed",
                "Inverse lane register ports/routing/area, source encoder/decode service and bank conflicts are unpriced",
                "One block at a time uses the inverse pool; this constructive schedule is not an optimum",
                "Dense-index partial state and complete-block read barriers avoid unsafe compacted in-place expansion",
                "Final outputs remain dense; no RHS programming-count reduction, capacity gain or energy measurement is inferred",
                "Fused versus separate partial/bias ALU work are alternatives, not verified device arithmetic",
                "Known inverse normalization folding changes row rescale exponents, not source decisions, codes, wire bytes or dots; forward source halves remain explicit",
                "Folded local values use a grouped integer operator; inherited campaign quality may use another arithmetic and is not new integer whole-model evidence",
                "Source comparator/key-tag bit, leading-bit and admission inventories are once per prepared source, not per N panel; source causality, queues, ports and physical energy are not priced by these counts",
            ],
        ),
    )
    print(
        "reservations checked",
        len(schedules),
        checked_packets,
        checked_operations,
        flush=True,
    )


if __name__ == "__main__":
    main()
