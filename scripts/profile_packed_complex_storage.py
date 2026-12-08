"""Same-budget source/context replay for a standard packed complex control.

An executed source campaign is the input; this program projects new contexts
and inventories, without asserting a new forward, physical ports or energy.
"""

import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path

from array_evidence_audit import digest
from convolution_context_headers import read_campaign
from convolution_residency import Contract, events
from experiment_evidence import save_report, source_provenance
from joint_column_storage import JointColumnContract
from ordered_column_storage import execution_keys
from packed_complex_contexts import project
from packed_complex_storage import footprint, maximum_cohort
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "packed_complex_contexts.py",
    "packed_complex_storage.py",
    "joint_column_storage.py",
    "typed_convolution_storage.py",
    "ordered_column_storage.py",
    "convolution_residency.py",
    "convolution_context_headers.py",
    "operand_replacement.py",
    "audit_coherent46_headers.py",
    "statistical_jsonl.py",
    "experiment_evidence.py",
    "spatial_source_packet.py",
)


def profile(
    source, label, argument_bytes=2**21, result_bytes=2**21, padded_source=True
):
    campaign, methods = read_campaign(source, [label])
    item = methods[label]
    with lines(source.parent / campaign["headers"]) as stream:
        records = [
            json.loads(line) for line in stream if json.loads(line)["case"] == label
        ]
    modes, packed_contexts = project(records, item["calls"])
    contract = JointColumnContract(
        memory=Contract(
            argument_bytes, result_bytes, padded_source=padded_source, queue_vectors=32
        )
    )
    rows = []
    for layer, call in item["calls"].items():
        channels, outputs = call["input_shape"][1], call["output_shape"][1]
        total = call["input_shape"][-1] * call["input_shape"][-2] // 16
        cases = {}
        for name in ("baseline", "packed-keep-prefix", "packed-direct-components"):
            packed = name != "baseline"
            direct = name == "packed-direct-components"
            if packed:
                cohort = maximum_cohort(
                    modes[layer], outputs, total, contract, direct_components=direct
                )
                use = footprint(
                    modes[layer], outputs, cohort, contract, direct_components=direct
                )
                contexts = packed_contexts[layer]
            else:
                plan = contract.plan(channels=channels, outputs=outputs, regions=total)
                cohort = plan["regions_per_batch"]
                use = plan["inventory"]
                contexts = item["contexts"][layer]
            work = events(
                "complex46",
                contexts,
                cohort,
                1,
                "lru",
                execution_keys=execution_keys(contexts),
            )
            work["geometric_padding_product_slots"] = (
                work["array_vectors"] * 256 * 128 - work["valid_macs"]
            )
            cases[name] = dict(
                regions_per_batch=cohort,
                inventory=use,
                events=work,
                prepared_code_bytes=sum(c.valid_k * c.valid_n for c in contexts),
            )
        rows.append(
            dict(
                layer=layer,
                selected_orbits=[list(key) for key in sorted(modes[layer].selected)],
                cases=cases,
            )
        )
    keys = tuple(rows[0]["cases"]["baseline"]["events"])
    totals = {
        name: {
            key: sum(row["cases"][name]["events"][key] for row in rows) for key in keys
        }
        for name in rows[0]["cases"]
    }
    deltas = {
        name: {key: totals[name][key] - totals["baseline"][key] for key in keys}
        for name in totals
        if name != "baseline"
    }
    return dict(contract=asdict(contract), layers=rows, totals=totals, deltas=deltas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--label", default="coherent46-minus-fp16")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    loaded = {
        Path(module.__file__).name
        for module in sys.modules.values()
        if getattr(module, "__file__", None)
        and Path(module.__file__).resolve().parent == ROOT / "scripts"
    }
    provenance = source_provenance(ROOT, sorted(set(SOURCES) | loaded))
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="running",
        **provenance,
        campaign=str(args.campaign.resolve().relative_to(ROOT)),
        campaign_sha256=digest(args.campaign),
        label=args.label,
        cases=[],
        limitations=[
            "Source/context projection from an existing complete CURRENT forward, not a new numerical adapter or full-network run. Original headers are audited before normalization.",
            "Exclusive static source mode is uniform over all N panels of an orbit/Kgroup; all three old prepared forms must be live. Packed source is shared by both new products.",
            "Same declared joint memory/queue/register contract. Extra16byte mode descriptor per selected orbit and256byte scratch are reservations, not physical bank/routing/controller proofs.",
            "Direct-component prefix removal is a separate proposed numerical schedule; only the primitive integer equivalence is executed, not a new complete pipeline.",
            "Geometrically valid and padding MAC slots are not counts of nonzero products or actual gating energy. Separate program-capacity bytes and backing useful bytes; no joules or target cycles.",
            "Known real embedding and exact integer lowering are baselines, not established PhD novelty. No new models or output arrays.",
        ],
    )
    for argument in (2**21, 2**19, 2**20):
        for padded in (True, False):
            case = profile(
                args.campaign, args.label, argument_bytes=argument, padded_source=padded
            )
            result["cases"].append(case)
            save_report(args.output / "report.json", result)
            print(
                "PACKED_BUDGET",
                argument,
                padded,
                json.dumps(case["totals"]),
                flush=True,
            )
    result["status"] = "complete"
    save_report(args.output / "report.json", result)


if __name__ == "__main__":
    main()
