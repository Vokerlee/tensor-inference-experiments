"""Check whether one shared value-only transfer protects an attention fallback."""

import argparse
import gzip
import json
from pathlib import Path

from compare_attention_joint_decision import solve
from compare_attention_late_reader import INGRESS, PROFILES
from compare_attention_protected_path import ROOT
from compare_attention_static_guards import preparation, residents, static_search


ARCHIVE = ROOT / "reports/statistics/2026-12-20-attention-static-guards/result.json.gz"
NAMES = {"late_exact_unified": "unified", "late_exact_split_fast": "split"}


def evaluate(layout, *, followup=False):
    name, lead, capacity, source = next(row for row in PROFILES if row[0] == layout)
    archived = json.loads(gzip.decompress(ARCHIVE.read_bytes()))[NAMES[name]]
    paths = [[tuple(packet) for packet in path] for path in archived["paths"]]
    paths = tuple(tuple(path) for path in paths)
    seed = next(row["full_scan"]["best"] for row in archived["adaptive"] if row["case"] == 18)
    fast = tuple(paths[i] for i in seed["accept"])
    slow = tuple(paths[i] for i in seed["reject"])
    common = tuple(set(a) & set(b) for a, b in zip(*archived["allowed"], strict=True))
    assert seed["observation"] == 130
    panel = tuple(seed["panel"])

    def run(fixed, init, deadline, *, extra=True, prefix=True, speculative=False, reverse=False):
        first, second = (fixed, fast) if reverse else (fast, fixed)
        return solve(first, second, 4, capacity, ingress=INGRESS, resident=init, prepared=preparation(lead, init),
                     fallback_deadline=deadline, source=source, observation_ready=seed["observation"],
                     lookahead=extra, common_lookahead=prefix, speculative_panel=speculative)

    calibration = run(slow, panel, seed["protected"][1][0], extra=False)["protected"]
    assert json.dumps(calibration) == json.dumps(seed["protected"])

    static = static_search(paths, common, 4, capacity, lead, source, lookahead=True)
    deadline = static["best"]["outcome"][0]
    assert deadline <= archived["common"]["best"]["outcome"][0]
    archived_pair = {tag: run(slow, panel, deadline, prefix=early)["protected"]
                     for tag, early in (("after_gate", False), ("common", True))}
    if followup:
        relaxations = {}
        for tag, prefix, speculative in (("after_gate", False, False), ("common", True, False),
                                         ("speculative", True, True)):
            earliest = None
            for ids in sorted({tuple(row["ids"]) for row in static["ties"]}):
                plan = tuple(paths[i] for i in ids)
                for init in residents((*fast, *plan), lead):
                    inverse = run(plan, init, deadline - 1, prefix=prefix, speculative=speculative,
                                  reverse=True)["protected"]
                    if inverse is None:
                        continue
                    refusal = inverse[0][0]
                    forward = run(plan, init, refusal, prefix=prefix, speculative=speculative)["protected"]
                    assert forward is not None and forward[0][0] < deadline and forward[1][0] == refusal
                    score = (refusal, forward[0][0])
                    if earliest is None or score < tuple(earliest["score"]):
                        earliest = dict(fallback=ids, panel=init, score=score, schedule=forward)
            relaxations[tag] = earliest
        return dict(layout=name, deadline=deadline, observation=seed["observation"],
                    new_static=static["best"], relaxations=relaxations)

    search = {"after_gate": None, "common": None}
    tested = 0
    for ids in sorted({tuple(row["ids"]) for row in static["ties"]}):
        plan = tuple(paths[i] for i in ids)
        for init in residents((*fast, *plan), lead):
            tested += 1
            for tag, early in (("after_gate", False), ("common", True)):
                outcome = run(plan, init, deadline, prefix=early)["protected"]
                best = search[tag]
                if outcome is not None and (best is None or outcome[0][0] < best["schedule"][0][0]):
                    search[tag] = dict(fallback=ids, panel=init, schedule=outcome)

    print(name, "static", deadline, "archived pair",
          {k: v[0][0] if v else None for k, v in archived_pair.items()}, "best",
          {k: v["schedule"][0][0] if v else None for k, v in search.items()}, flush=True)
    return dict(layout=name, observation=seed["observation"], capacity=capacity, old_static=archived["common"]["best"],
                old_paid=seed, fast=fast, old_fallback=slow, new_static=static["best"], static_ties=len(static["ties"]),
                archived_pair=archived_pair, protected=search, pairs_tested=tested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=NAMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.layout, followup=args.followup), separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
