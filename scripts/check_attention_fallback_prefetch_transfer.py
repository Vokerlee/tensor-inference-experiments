"""Transfer the incumbent-first P/V prefix without searching new hints or ports."""

import argparse
import gzip
from itertools import product
from hashlib import sha256
import json
from pathlib import Path

from attention_common_panel_prefetch import ARCHIVE, NAMES
from compare_attention_joint_decision import State, arrival, continuation_search, successors
from compare_attention_late_reader import INGRESS, PROFILES
from compare_attention_protected_path import ROOT, TIMING, archive
from compare_attention_static_guards import audited_paths, eligibility, observation_ready, preparation, static_search


PRIOR = ROOT / "reports/statistics/2026-12-20-attention-common-panel-prefetch"
CALIBRATION = (18, 21)
DIVISOR = 128


def action_start(state, action):
    op = action[0]
    if op == "F":
        return state.prepared
    if op == "P":
        row, packet = action[1:3]
        return max(state.prepared, state.matrix, arrival(packet[1] - 1, row, INGRESS))
    assert op == "R" and action[1] == state.returns[0][0]
    return max(state.prepared, state.returns[0][1])


def fixed_prefix(incumbent, paths, ticks, cap, lead, source, gate):
    family = tuple(paths[i] for i in incumbent["ids"])
    resident = incumbent["panel"]
    initial = State(matrix=-ticks, resident=resident, prepared=preparation(lead, resident))
    state = initial
    limit = family[0][-1][1]
    prefix, starts = [], []
    for action in incumbent["outcome"][2]:
        start = action_start(state, action)
        if start >= gate:
            break
        next_states = dict(successors(family, state, ticks, cap, 0, limit, INGRESS, source, lookahead=True))
        state = next_states[action]
        prefix.append(action)
        starts.append((start, state.prepared))
    return family, initial, tuple(prefix), starts


def prefix_state(family, initial, prefix, ticks, cap, source):
    limit = family[0][-1][1]
    state = initial
    for action in prefix:
        speculative = {action[1]} if action[0] == "F" else None
        possible = dict(successors(family, state, ticks, cap, 0, limit, INGRESS, source,
                                   lookahead=True, panels=speculative))
        state = possible.get(action)
        if state is None:
            return None
    return state


def compatible_finish(family, initial, prefix, ticks, cap, source, ready):
    state = prefix_state(family, initial, prefix, ticks, cap, source)
    if state is None:
        return None
    limit = family[0][-1][1]
    finish = continuation_search(ticks, cap, limit, INGRESS, source, lookahead=True)
    result = finish(family, state, ready)
    finish.cache_clear()
    return result


def certified_ceiling(paths, choices, initial, prefix, ticks, cap, source, ready, deadline):
    consumed = tuple(tuple(a[2] for a in prefix if a[0] == "P" and a[1] == row) for row in range(2))
    eligible = [sorted(i for i in legal if paths[i][:len(seen)] == seen)
                for legal, seen in zip(choices, consumed, strict=True)]
    seen_counts = tuple(map(len, consumed))
    limit = paths[0][-1][1]
    best = None
    searched = 0
    priced_floor = 0
    for ids in product(*eligible):
        family = tuple(paths[i] for i in ids)
        state = prefix_state(family, initial, prefix, ticks, cap, source)
        if state is None:
            continue
        remaining = [path[count:] for path, count in zip(family, seen_counts, strict=True)]
        unique = set().union(*remaining) - {state.resident}
        floor = max(state.prepared, ready) + len(unique) * TIMING["panel_ticks"]
        floor += sum(map(len, remaining)) * TIMING["lhs_ticks"]
        floor += (2 - state.retired) * TIMING["return_ticks"] + source.exact_read_ticks(limit)
        if floor >= deadline:
            priced_floor += 1
            continue
        finish = continuation_search(ticks, cap, limit, INGRESS, source, lookahead=True)
        result = finish(family, state, ready)
        finish.cache_clear()
        searched += 1
        if result is not None and result[0] < deadline:
            candidate = dict(ids=ids, outcome=result)
            if best is None or (result[:2], ids) < (best["outcome"][:2], best["ids"]):
                best = candidate
    return dict(best=best, searched=searched, priced_floor=priced_floor)


def sweep(head_cases, layout, frozen):
    name, lead, cap, source = layout
    first, second = head_cases
    paths = audited_paths(first)
    assert paths == audited_paths(second)
    assert first["ticks"] == second["ticks"] == 4
    allowed = [eligibility(case, paths, DIVISOR) for case in head_cases]
    common = tuple(a & b for a, b in zip(*allowed, strict=True))
    shared = static_search(paths, common, 4, cap, lead, source, lookahead=True)
    incumbent = shared["best"]
    deadline = incumbent["outcome"][0]
    family, initial, prefix, starts = fixed_prefix(incumbent, paths, 4, cap, lead, source, frozen["observation"])
    reject = compatible_finish(family, initial, prefix, 4, cap, source, frozen["observation"])
    assert reject is not None and reject[0] == deadline
    decisions = []
    for case, choices in zip(head_cases, allowed, strict=True):
        specialized = static_search(paths, choices, 4, cap, lead, source, lookahead=True)
        assert specialized["best"]["outcome"][0] <= deadline
        available = all(index in options for index, options in zip(frozen["ids"], choices, strict=True))
        transferred = None
        if available:
            candidate = tuple(paths[i] for i in frozen["ids"])
            result = compatible_finish(candidate, initial, prefix, 4, cap, source, frozen["observation"])
            transferred = result[0] if result is not None else None
        # When even independently optimized static scheduling ties, late
        # selection has no possible acceptance margin in the declared menu.
        optimistic = None
        if specialized["best"]["outcome"][0] < deadline:
            optimistic = certified_ceiling(paths, choices, initial, prefix, 4, cap, source,
                                           frozen["observation"], deadline)
            if optimistic["best"]:
                assert specialized["best"]["outcome"][0] <= optimistic["best"]["outcome"][0] < deadline
            if transferred is not None and transferred < deadline:
                assert optimistic["best"]["outcome"][0] <= transferred
        decisions.append(dict(pair=case["pair"], best_known=specialized["best"]["outcome"][0],
                              best_ids=specialized["best"]["ids"], allowed=list(map(sorted, choices)),
                              frozen_certified=available, transferred=transferred, oracle=optimistic))
    return dict(name=name, head=first["head"], shared=deadline, static_ids=incumbent["ids"],
                initial=incumbent["panel"], prefix=prefix, link_times=starts, gate=frozen["observation"], decisions=decisions)


def run(layout):
    data = ARCHIVE.read_bytes()
    rows = json.loads(gzip.decompress(data))[NAMES[layout[0]]]
    seed = next(row["full_scan"]["best"] for row in rows["adaptive"] if row["case"] == CALIBRATION[0])
    frozen = dict(ids=tuple(seed["accept"]), observation=seed["observation"])
    assert frozen["observation"] == observation_ready(tuple(rows["paths"][i] for i in frozen["ids"]), True) == 130
    by_head = {}
    for case in archive("attention-common-path-guard")["cases"]:
        if case["ticks"] != 4:
            continue
        head = tuple(case["head"])
        pair = tuple(case["pair"])
        # Prefer the archived record at the target divisor. A stricter
        # replay otherwise rescales the archived absolute allowance.
        matching = by_head.setdefault(head, {})
        if pair not in matching or matching[pair]["k"] < case["k"]:
            matching[pair] = case
    all_results = [sweep([cases[pair] for pair in sorted(cases)], layout, frozen)
                   for _, cases in sorted(by_head.items()) if len(cases) == 2]
    calibration = next(x for x in all_results if x["head"] == [512, 5, 4])
    stored = json.loads((PRIOR / f"{NAMES[layout[0]]}-refusal.json").read_bytes())
    assert calibration["shared"] == stored["deadline"]
    assert calibration["decisions"][0]["transferred"] == stored["relaxations"]["speculative"]["score"][1]
    held = [x for x in all_results if x is not calibration]
    assert len(held) == 3
    return dict(calibration=calibration, held=held, frozen=frozen,
                no_distinct_capture=[list(head) for head, cases in by_head.items() if len(cases) != 2],
                control_sha256=sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=NAMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(next(row for row in PROFILES if row[0] == args.layout)),
                                      separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
