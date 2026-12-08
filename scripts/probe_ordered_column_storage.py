"""Compare executed global/column controls under matched memory/cache budgets."""

import argparse
from functools import partial
from dataclasses import asdict
from pathlib import Path

from array_evidence_audit import digest
from convolution_context_headers import read_campaign
from convolution_residency import Contract, events
from experiment_evidence import save_report, source_provenance
from ordered_column_storage import (
    execution_keys,
    footprint,
    maximum_cohort,
    spatial_accesses,
)
from typed_convolution_storage import (
    ResultLayout,
    footprint as global_footprint,
    maximum_cohort as global_maximum,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "ordered_column_storage.py",
    "typed_convolution_storage.py",
    "convolution_context_headers.py",
    "convolution_residency.py",
    "operand_replacement.py",
    "spatial_source_packet.py",
    "audit_coherent46_headers.py",
    "statistical_jsonl.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rowwise-columns", action="store_true")
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    prefix = "coherent46-rowwise-" if args.rowwise_columns else "coherent46-ordered-"
    ordered = tuple(prefix + fmt for fmt in ("fp32", "fp16", "bf16"))
    packed = tuple("coherent46-packed-" + fmt for fmt in ("fp32", "fp16", "bf16"))
    current_report, current = read_campaign(args.current, ordered)
    baseline_report, baseline = read_campaign(args.baseline, packed)
    for key in (
        "reference_sha256",
        "input_identity",
        "selected_layers",
        "native_repeats",
        "scope_sha256",
    ):
        if current_report[key] != baseline_report[key]:
            raise ValueError("matched current inputs, reference and scope required")
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="running",
        **provenance,
        inputs=[
            dict(path=str(path.resolve().relative_to(ROOT)), sha256=digest(path))
            for path in (args.current, args.baseline)
        ],
        scenarios=[],
        limitations=[
            "Same current24-layer128px decoder crop; regrouped codes/support, not a new whole-network execution at larger cohorts or population/task acceptance.",
            "Conditional 2MiB argument/result arenas, source residency and explicit queue/tag/workspace/caller reservations. Source encoder is a reservation, not physical bank/throughput proof.",
            "Keep conservative36-plane version tags; only executed coordinate/inverse arrays shrink. Initialize all36 state planes over time and retain all46 source forms and three fixed returns.",
            "Cache policy controls and execution permutations are known scheduling mechanisms, not a novel selector. MIN bounds equal-slot fills, not unequal useful tail bytes.",
            "Spatial partials perform56RN FP32 reads and72RN writes plus16RN final reads. These are logical edges; full vertical retention can map edges to different memories. No free postprocessing, physical SRAM placement, time or energy is credited.",
        ],
    )
    for old_label, new_label in zip(packed, ordered, strict=True):
        old, new = baseline[old_label], current[new_label]
        if old["case"]["vs_native"] != new["case"]["vs_native"]:
            raise ValueError("current numerical control changed")
        for layer, call in new["calls"].items():
            contexts = new["contexts"][layer]
            old_contexts = old["contexts"][layer]
            if len(contexts) != len(old_contexts):
                raise ValueError("product context coverage changed")
            for a, b in zip(contexts, old_contexts, strict=True):
                if (
                    a.panel,
                    a.group,
                    a.order,
                    a.valid_k,
                    a.valid_n,
                    a.region_rows.tobytes(),
                ) != (
                    b.panel,
                    b.group,
                    b.order,
                    b.valid_k,
                    b.valid_n,
                    b.region_rows.tobytes(),
                ):
                    raise ValueError("current codes/support context changed")
            c, n = call["input_shape"][1], call["output_shape"][1]
            regions = call["input_shape"][-1] * call["input_shape"][-2] // 16
            layout = ResultLayout("complex46", new["case"]["coordinate_state_format"])
            keys = execution_keys(contexts)
            for padded in (False, True):
                contract = Contract(2097152, 2097152, padded_source=padded)
                for slots in (1, 4, 16):
                    for streamed in (False, True):
                        size = (
                            partial(maximum_cohort, rowwise=args.rowwise_columns)
                            if streamed
                            else global_maximum
                        )
                        inventory = (
                            partial(footprint, rowwise=args.rowwise_columns)
                            if streamed
                            else global_footprint
                        )
                        cohort = size(layout, c, n, regions, slots, contract)
                        if not cohort:
                            continue
                        use = inventory(layout, c, n, cohort, slots, contract)
                        policies = {
                            policy: events(
                                "complex46",
                                contexts,
                                cohort,
                                slots,
                                policy,
                                execution_keys=keys if streamed else None,
                            )
                            for policy in ("lru", "mru", "min")
                        }
                        original = events(
                            "complex46",
                            contexts,
                            16,
                            slots,
                            "lru",
                            execution_keys=keys if streamed else None,
                        )
                        if original["array_vectors"] != call["work"]["issued_vectors"]:
                            raise ValueError("retile changed array work")
                        result["scenarios"].append(
                            dict(
                                case=new_label if streamed else old_label,
                                layer=layer,
                                channels=c,
                                outputs=n,
                                regions=regions,
                                contract=asdict(contract),
                                slots=slots,
                                cohort_regions=cohort,
                                inventory=use,
                                next_cohort_inventory=None
                                if cohort == regions
                                else inventory(
                                    layout, c, n, cohort + 1, slots, contract
                                ),
                                execution_order="panel,column,K,orbit,piece,row"
                                if streamed
                                else "panel,K,orbit,piece,row",
                                policies=policies,
                                original_cohort_lru=original,
                                spatial_logical_accesses=spatial_accesses(regions, n),
                                inherited_quality=new["case"]["vs_native"],
                            )
                        )
            print("ORDERED_STORAGE_LAYER", new_label, layer, flush=True)
    summaries = []
    for label in (*packed, *ordered):
        for padded in (False, True):
            for slots in (1, 4, 16):
                rows = [
                    r
                    for r in result["scenarios"]
                    if r["case"] == label
                    and r["contract"]["padded_source"] == padded
                    and r["slots"] == slots
                ]
                summaries.append(
                    dict(
                        case=label,
                        padded_source=padded,
                        slots=slots,
                        layers=len(rows),
                        minimum_cohort=min(r["cohort_regions"] for r in rows),
                        maximum_cohort=max(r["cohort_regions"] for r in rows),
                        policies={
                            policy: {
                                key: sum(row["policies"][policy][key] for row in rows)
                                for key in rows[0]["policies"][policy]
                            }
                            for policy in ("lru", "mru", "min")
                        },
                        spatial_logical_accesses={
                            key: sum(
                                row["spatial_logical_accesses"][key] for row in rows
                            )
                            for key in rows[0]["spatial_logical_accesses"]
                        },
                    )
                )
    result.update(status="complete", summaries=summaries)
    save_report(args.output / "report.json", result)


if __name__ == "__main__":
    main()
