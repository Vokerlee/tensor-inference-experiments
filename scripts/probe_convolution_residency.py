"""Compare current convolution contexts under a common declared memory budget.

Reads existing lossless capsules directly. No model, source tensor or output is
created. Recorded code support stays fixed; regrouping is not a new NN forward.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

from array_evidence_audit import digest
from convolution_context_headers import read_campaign
from convolution_residency import Contract, events, footprint, maximum_cohort
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "convolution_context_headers.py",
    "convolution_residency.py",
    "operand_replacement.py",
    "spatial_source_packet.py",
    "audit_bf16_control_headers.py",
    "audit_coherent46_headers.py",
    "compare_bf16_resource_controls.py",
    "statistical_jsonl.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def candidate_slots(method, channels, outputs, regions, context_count, contract):
    possible = [
        s
        for s in (1, 4, 16, 32, 64)
        if s <= context_count
        and maximum_cohort(method, channels, outputs, regions, s, contract)
    ]
    one = footprint(method, channels, outputs, 1, 1, contract)
    free = contract.argument_bytes - one["argument_peak_bytes"]
    full = min(context_count, 1 + free // one["weight_slot_bytes"])
    if full > 0 and maximum_cohort(method, channels, outputs, regions, full, contract):
        possible.append(full)
    return sorted(set(possible))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integer", type=Path, required=True)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument(
        "--budgets", nargs="+", type=int, default=[1048576, 2097152, 4194304]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not args.budgets
        or len(set(args.budgets)) != len(args.budgets)
        or min(args.budgets) < 524288
    ):
        parser.error("distinct budgets of at least512KiB required")
    provenance = source_provenance(ROOT, SOURCES)
    integer, methods = read_campaign(
        args.integer,
        [
            "coherent46-both-sum",
            "int8-quadratic-f4",
            "raw-scale-isolated-weight-fixed1",
        ],
    )
    bf16, extra = read_campaign(args.bf16, ["bf16-f4"])
    for key in (
        "reference_sha256",
        "input_identity",
        "selected_layers",
        "native_repeats",
        "scope_sha256",
    ):
        if integer[key] != bf16[key]:
            raise ValueError("matched numerical input/scope/reference required")
    methods.update(extra)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        input_reports=[
            dict(path=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
            for p in (args.integer, args.bf16)
        ],
        settings=dict(
            budgets=args.budgets,
            slot_candidates=[1, 4, 16, 32, 64, "maximum-feasible"],
            policies=["lru", "mru", "min"],
            source_layouts=["valid-compact", "padded-K-block"],
            encoder_workspace_bytes=262144,
            receiver_workspace_bytes=65536,
            queue_vectors=8,
        ),
        cases=[],
        limitations=[
            "Conditional single-context WS action/storage model; no physical bank/port/overlap/clock/energy model.",
            "All source codes/scales for a cohort remain resident across N panels. Each N panel completes K accumulation and inverse before reuse; no external partial-state spill is credited.",
            "Backing prepared-bank fetches, padded ARG fills, useful and padded PE programming are different counters. Prepared banks reside outside the ARG arena; their location/capacity is unspecified.",
            "Cache policies start cold per layer. MIN knows the future and is only a comparison bound. Slot choice uses sampled candidates, not an optimal joint schedule or a new runtime selector.",
            "Per-layer quality is not additive; inherited whole-decoder quality belongs to each existing uniform policy. No model is rerun at new cohort sizes.",
            "Encoder and receiver scratch are explicit reservations, not proved RTL requirements. Output-copy, prefix, metadata and return queues are charged; input backing storage, preparation, physical ports and original vector/skip consumers are outside this model.",
            "Existing full complex state is charged. Known conjugate-packed storage and other inverse/dataflow schedules remain strong unimplemented comparison variants, not assumed free.",
        ],
    )
    for label, item in methods.items():
        case = dict(
            case=label,
            method=item["method"],
            inherited_quality=item["case"]["vs_native"],
            layers=[],
        )
        report["cases"].append(case)
        for layer, call in item["calls"].items():
            channels, outputs = call["input_shape"][1], call["output_shape"][1]
            regions = call["input_shape"][-1] * call["input_shape"][-2] // 16
            contexts = item["contexts"][layer]
            current = dict(
                layer=layer,
                channels=channels,
                outputs=outputs,
                regions=regions,
                context_count=len(contexts),
                recorded_fixed_return_vectors=call["work"].get(
                    "fixed_return_vectors", call["work"]["issued_vectors"]
                ),
                scenarios=[],
            )
            case["layers"].append(current)
            memo = {}
            for budget in args.budgets:
                for padded in (False, True):
                    contract = Contract(budget, budget, padded_source=padded)
                    for slots in candidate_slots(
                        item["method"],
                        channels,
                        outputs,
                        regions,
                        len(contexts),
                        contract,
                    ):
                        cohort = maximum_cohort(
                            item["method"], channels, outputs, regions, slots, contract
                        )
                        inventory = footprint(
                            item["method"], channels, outputs, cohort, slots, contract
                        )
                        if (
                            inventory["argument_peak_bytes"] > budget
                            or inventory["result_peak_bytes"] > budget
                        ):
                            raise ValueError(
                                "cohort reservation exceeded declared memory"
                            )
                        policies = {}
                        for policy in ("lru", "mru", "min"):
                            key = (cohort, slots, policy)
                            if key not in memo:
                                memo[key] = events(
                                    item["method"], contexts, cohort, slots, policy
                                )
                            policies[policy] = memo[key]
                        if policies["min"]["backing_fetch_events"] > min(
                            policies[p]["backing_fetch_events"] for p in ("lru", "mru")
                        ):
                            raise ValueError("offline cache bound violated")
                        current["scenarios"].append(
                            dict(
                                contract=asdict(contract),
                                slots=slots,
                                cohort_regions=cohort,
                                inventory=inventory,
                                policies=policies,
                            )
                        )
            save_report(args.output / "report.json", report)
            print("RESIDENCY_LAYER", label, len(case["layers"]), flush=True)
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
