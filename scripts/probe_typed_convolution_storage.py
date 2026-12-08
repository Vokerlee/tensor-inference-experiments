"""Compare current typed-state contexts under common conditional byte budgets."""

import argparse
from dataclasses import asdict
from pathlib import Path

from array_evidence_audit import digest
from convolution_context_headers import read_campaign
from convolution_residency import Contract, events
from experiment_evidence import save_report, source_provenance
from typed_convolution_storage import (
    ResultLayout,
    ServiceStorage,
    footprint,
    maximum_cohort,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "typed_convolution_storage.py",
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
PACKED = tuple("coherent46-packed-" + fmt for fmt in ("fp32", "fp16", "bf16"))
QUADRATIC = tuple("quadratic-" + fmt + "-column" for fmt in ("fp32", "fp16", "bf16"))
LOCAL = ("raw-scale-isolated-weight-fixed1",)


def result_layout(item):
    if item["method"] == "f2-local":
        return ResultLayout("f2-local", "fp32")
    case = item["case"]
    expected = "packed-column" if item["method"] == "complex46" else "column"
    if case.get("coordinate_inverse_layout") != expected:
        raise ValueError("matching implemented packed or column inverse required")
    return ResultLayout(item["method"], case["coordinate_state_format"])


def slot_candidates(layout, channels, outputs, regions, contexts, contract, service):
    one = footprint(layout, channels, outputs, 1, 1, contract, service)
    remaining = contract.argument_bytes - one["argument_peak_bytes"]
    full = min(4096, contexts, 1 + remaining // one["weight_slot_bytes"])
    candidates = set((1, 4, 16, 32, 64, full))
    return sorted(
        slots
        for slots in candidates
        if 1 <= slots <= min(4096, contexts)
        and maximum_cohort(layout, channels, outputs, regions, slots, contract, service)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--quadratic", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument(
        "--budgets", nargs="+", type=int, default=[1048576, 2097152, 4194304]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.budgets)) != len(args.budgets) or min(args.budgets) < 524288:
        parser.error("distinct budgets of at least512KiB required")
    provenance = source_provenance(ROOT, SOURCES)
    reports, methods = [], {}
    for path, labels in (
        (args.packed, PACKED),
        (args.quadratic, QUADRATIC),
        (args.local, LOCAL),
    ):
        report, current = read_campaign(path, labels)
        if reports:
            for key in (
                "reference_sha256",
                "input_identity",
                "selected_layers",
                "native_repeats",
                "scope_sha256",
            ):
                if report[key] != reports[0][key]:
                    raise ValueError("matched numerical input/scope/reference required")
        reports.append(report)
        methods.update(current)
    service = ServiceStorage()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="running",
        **provenance,
        input_reports=[
            dict(path=str(path.resolve().relative_to(ROOT)), sha256=digest(path))
            for path in (args.packed, args.quadratic, args.local)
        ],
        settings=dict(
            budgets=args.budgets,
            service_storage=asdict(service),
            source_layouts=["valid-compact", "padded-K-block"],
            policies=["lru", "mru", "min"],
        ),
        cases=[],
        limitations=[
            "Conditional one-active-PE-context WS storage/action model. No physical banks, shared vector/skip users, overlap, chip clocks or energy prices are established.",
            "Source codes/scales/support for a cohort remain resident across N panels; each panel finishes its K sums/inverse before reuse. No external state spill, prefix/inverse/caller aliasing or double-buffer overlap is credited.",
            "Typed owned/inverse arrays follow the executed packed/column controls. Full128-lane raw prefix/return/inflight reservations, version/prefix tags, descriptors and caller-panel copy remain separate. F2 retains its existing richer role metadata and FP32 state.",
            "Encoder262144B, receiver65536B and64bit version/prefix tags are explicit reservations, not minimum or implemented RTL requirements. Prepared weight backing placement/capacity is unspecified.",
            "PE programming and ARG backing fetches are different edges. LRU/MRU are known cold-cache controls; MIN uses the future and bounds equal-slot misses/fills, not unequal useful-tail byte costs. Slot candidates are sampled, not an optimal joint schedule.",
            "Current fixed-code contexts are regrouped, not recomputed. Inherited numerical quality belongs to each earlier R16 policy. No whole-network numerical equivalence at new cohorts or per-layer additive quality is claimed.",
        ],
    )
    for label, item in methods.items():
        layout = result_layout(item)
        case = dict(
            case=label,
            result_layout=asdict(layout),
            inherited_quality=item["case"]["vs_native"],
            layers=[],
        )
        result["cases"].append(case)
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
                    for slots in slot_candidates(
                        layout,
                        channels,
                        outputs,
                        regions,
                        len(contexts),
                        contract,
                        service,
                    ):
                        cohort = maximum_cohort(
                            layout, channels, outputs, regions, slots, contract, service
                        )
                        inventory = footprint(
                            layout, channels, outputs, cohort, slots, contract, service
                        )
                        policies = {}
                        for policy in ("lru", "mru", "min"):
                            key = cohort, slots, policy
                            if key not in memo:
                                memo[key] = events(
                                    layout.input_geometry,
                                    contexts,
                                    cohort,
                                    slots,
                                    policy,
                                )
                            policies[policy] = memo[key]
                        current["scenarios"].append(
                            dict(
                                contract=asdict(contract),
                                slots=slots,
                                cohort_regions=cohort,
                                inventory=inventory,
                                policies=policies,
                            )
                        )
            save_report(args.output / "report.json", result)
            print("TYPED_STORAGE_LAYER", label, len(case["layers"]), flush=True)
    result["status"] = "complete"
    save_report(args.output / "report.json", result)


if __name__ == "__main__":
    main()
