"""Summarize separate programming/fetch counters without assigning energy prices."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from array_evidence_audit import digest
from convolution_residency import Contract, footprint
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
EVENTS = (
    "pe_program_events",
    "pe_program_useful_code_bytes",
    "pe_program_padded_code_bytes",
    "backing_fetch_events",
    "backing_fetch_useful_code_bytes",
    "backing_fetch_scale_bytes",
    "backing_fetch_descriptor_bytes",
    "array_vectors",
    "valid_macs",
)


def summarize(path):
    with lines(path) as stream:
        report = json.load(stream)
    if report["status"] != "complete":
        raise ValueError("complete memory sweep required")
    rows = []
    for case in report["cases"]:
        grouped = defaultdict(list)
        for layer in case["layers"]:
            choices = defaultdict(list)
            for scenario in layer["scenarios"]:
                c = Contract(**scenario["contract"])
                r, slots = scenario["cohort_regions"], scenario["slots"]
                inventory = footprint(
                    case["method"], layer["channels"], layer["outputs"], r, slots, c
                )
                if (
                    inventory != scenario["inventory"]
                    or inventory["argument_peak_bytes"] > c.argument_bytes
                    or inventory["result_peak_bytes"] > c.result_bytes
                ):
                    raise ValueError("recorded storage inventory is inconsistent")
                if r < layer["regions"]:
                    following = footprint(
                        case["method"],
                        layer["channels"],
                        layer["outputs"],
                        r + 1,
                        slots,
                        c,
                    )
                    if (
                        following["argument_peak_bytes"] <= c.argument_bytes
                        and following["result_peak_bytes"] <= c.result_bytes
                    ):
                        raise ValueError("cohort is not maximal for its reservation")
                policies = scenario["policies"]
                for name in EVENTS:
                    if name.startswith("backing_"):
                        continue
                    if len({v[name] for v in policies.values()}) != 1:
                        raise ValueError(
                            "cache replacement changed PE work or products"
                        )
                choices[c.argument_bytes, c.padded_source].append(scenario)
            for key, scenarios in choices.items():
                # Explicit comparison policies, not a trained or live controller.
                static_one = next(s for s in scenarios if s["slots"] == 1)
                static_cap16 = max(
                    (s for s in scenarios if s["slots"] <= 16), key=lambda s: s["slots"]
                )
                # Offline selection on this recorded trace, not an online guarantee.
                offline = min(
                    scenarios,
                    key=lambda s: (
                        sum(
                            s["policies"]["min"][k]
                            for k in (
                                "backing_fetch_useful_code_bytes",
                                "backing_fetch_scale_bytes",
                                "backing_fetch_descriptor_bytes",
                            )
                        ),
                        s["policies"]["min"]["pe_program_padded_code_bytes"],
                    ),
                )
                for strategy, chosen, policy in (
                    ("one-slot-LRU", static_one, "lru"),
                    ("cache-up-to16-LRU", static_cap16, "lru"),
                    ("cache-up-to16-MRU", static_cap16, "mru"),
                    ("offline-sampled-min-fetch", offline, "min"),
                ):
                    grouped[*key, strategy].append(
                        dict(
                            layer=layer["layer"],
                            cohort_regions=chosen["cohort_regions"],
                            slots=chosen["slots"],
                            events=chosen["policies"][policy],
                            recorded_fixed_return_vectors=layer[
                                "recorded_fixed_return_vectors"
                            ],
                        )
                    )
        for (budget, padded, strategy), layers in grouped.items():
            rows.append(
                dict(
                    case=case["case"],
                    method=case["method"],
                    argument_and_result_budget_bytes=budget,
                    padded_source=padded,
                    strategy=strategy,
                    inherited_quality=case["inherited_quality"],
                    layers=layers,
                    totals={
                        **{
                            k: sum(layer["events"][k] for layer in layers)
                            for k in EVENTS
                        },
                        "recorded_fixed_return_vectors": sum(
                            layer["recorded_fixed_return_vectors"] for layer in layers
                        ),
                    },
                )
            )
    return dict(parent_sha256=digest(path), summaries=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "convolution_residency.py",
            "operand_replacement.py",
            "spatial_source_packet.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    result = summarize(args.source)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            **result,
            limitations=[
                "Static one-slot and sampled cache-up-to16 choices use shape/budget only; offline-sampled-min-fetch additionally uses the entire recorded future trace.",
                "No energy prices, chip times, globally optimal joint schedule, physical bank readiness or new NN quality measurement follows.",
                "Prepared backing placement and capacity remain outside the modeled ARG/result arenas. Original vector/skip users and complete input/output storage are not removed.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
