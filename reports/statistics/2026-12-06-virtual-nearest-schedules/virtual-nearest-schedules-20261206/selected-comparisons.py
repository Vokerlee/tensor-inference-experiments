"""Select conditional action examples; no physical cost function is assumed."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def load(path):
    report = json.loads(path.read_text())
    assert report["status"] == "complete"
    return report


def policy_key(profile):
    p = profile["policy"]
    return (
        profile["contract_key"],
        p["source"],
        p["loop"],
        p["weights"],
        profile["line_bytes"],
    )


def priority(row):
    return (
        row["array_context_activations"],
        row["general_source_bytes"],
        row["general_weight_code_bytes"],
        row["argument_reserved_bytes"],
        *row["tile_windows"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--virtual", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expanded, virtual = load(args.expanded), load(args.virtual)
    assert expanded["evidence"] == virtual["evidence"]
    assert expanded["profiles_checked"] == 2016 and virtual["profiles_checked"] == 720
    raw = {policy_key(p): p for p in virtual["profiles"] if p["mode"] == "raw-stream"}
    pairs = []
    for p in virtual["profiles"]:
        if p["mode"] != "producer-stream" or not p["padded_source"]:
            continue
        a = min(x["array_context_activations"] for x in raw[policy_key(p)]["frontier"])
        b = min(x["array_context_activations"] for x in p["frontier"])
        pairs.append(
            dict(
                policy_key=policy_key(p),
                raw_contexts=a,
                producer_contexts=b,
                verdict=(
                    "equal"
                    if a == b
                    else "producer-fewer" if b < a else "producer-more"
                ),
            )
        )
    assert len(pairs) == 120
    fields = (
        "cohorts",
        "windows",
        "cache_slots",
        "weight_fetches",
        "array_context_activations",
        "array_program_code_bytes",
        "general_source_bytes",
        "general_weight_code_bytes",
        "general_weight_scale_bytes",
        "argument_reserved_bytes",
        "result_reserved_bytes",
        "frontend_scalar_additions",
        "frontend_source_code_value_bytes",
        "frontend_retained_write_bytes",
        "frontend_retained_read_bytes",
    )
    selected = []
    for group, report in (("expanded", expanded), ("virtual", virtual)):
        for p in report["profiles"]:
            if sum(p["active_planes"]) != 9 or not p["elide_inactive_frontend"]:
                continue
            q = p["policy"]
            if (q["source"], q["loop"], q["weights"], p["line_bytes"]) != (
                "retained",
                "cohort",
                "padded",
                0,
            ):
                continue
            if p["mode"].startswith("producer-") and not p["padded_source"]:
                continue
            best = min(p["frontier"], key=priority)
            fewer_fetches = min(
                p["frontier"], key=lambda x: (x["weight_fetches"], *priority(x))
            )
            selected.append(
                dict(
                    ownership=group,
                    contract=p["contract_key"],
                    mode=p["mode"],
                    selected={k: best[k] for k in fields},
                    minimum_fetch_plan={k: fewer_fetches[k] for k in fields},
                )
            )
    result = dict(
        expanded_sha256=sha256(args.expanded.read_bytes()).hexdigest(),
        virtual_sha256=sha256(args.virtual.read_bytes()).hexdigest(),
        selection="contexts, then source reads, then backing weight bytes, argument bytes, tile dimensions; not energy",
        scope="five nearest2 contracts, all source/loop/weight/im2col policies, MRU, producer pixel128",
        verdicts=dict(Counter(p["verdict"] for p in pairs)),
        comparisons=pairs,
        selected=selected,
    )
    assert result["verdicts"] == {"equal": 120}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["verdicts"]))
    for s in selected:
        if s["ownership"] == "virtual":
            r = s["selected"]
            print(
                s["contract"],
                s["mode"],
                r["cohorts"],
                r["array_context_activations"],
                r["weight_fetches"],
                r["cache_slots"],
            )


if __name__ == "__main__":
    main()
