"""Verify every searched timing certificate and the coverage of the unseen tree."""

import argparse
from fractions import Fraction
import gzip
from math import prod
import json
from pathlib import Path

from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check
from audit_conv_receiver_schedule import verify_bound, verify_receiver_storage
from conv_receiver_schedule import compile_program
from conv_timed_mask_search import cases, prefix_size


CHAIN = {"matrix", "issue_start", "cast_launch", "cast_commit", "input_ready", "F"}


def retained_path(program, begin_tile, ticks):
    first = program.input_ends[begin_tile - 1]
    last = program.input_ends[begin_tile]
    tile_origin = program.tile_boundaries[begin_tile]
    end = {first: 0}
    for node in range(tile_origin, last + 1):
        event = program.events[node]
        if event.kind not in CHAIN:
            continue
        parents = [end[parent] + lag for parent, lag in event.parents if parent in end]
        if parents:
            duration = ticks if event.kind == "F" else event.duration
            end[node] = max(parents) + duration
    return end[last]


def independent_options(row, setup, spec):
    path = "im2col" if setup["mode"] == "direct" else "winograd"
    options = []
    for i, stage in enumerate(row[path]["stages"]):
        _, high, realized, _, _ = stage[setup["receiver"]]
        criterion = realized if setup["policy"] == "realized" else high
        if Fraction(criterion, row["amplitude"]) <= Fraction(1, spec["tolerance_denominator"]):
            options.append(i)
    return options


def verify_options(stored, setup, group, spec, link):
    choices = [dict(record) for record in stored]
    for row, records in zip(group, choices, strict=True):
        assert list(records) == independent_options(row, setup, spec)
        for prefix, duration in records.items():
            ghost, _, _ = compile_program(setup, [row, row], spec | {"tile_count": 2}, link, [prefix, prefix])
            assert 0 < duration <= retained_path(ghost, 1, spec["token_ticks"])
    return choices


def lower_resources(count, setup, spec):
    latency, interval, slots, issue, _, _ = setup["rate"]
    ntiles = spec["tiles_per_input_pattern"]
    packets = ntiles * (36 if setup["mode"] == "direct" else 16)
    returns = ntiles * (32 if setup["mode"] == "external" else 8)
    issues = 2 * packets - count
    return max(issues * issue, count * interval, Fraction(count * latency, slots),
               (returns + issues) * spec["token_ticks"])


def continuation_floors(choices, size=prefix_size):
    result = []
    for start in range(len(choices) + 1):
        remaining = {0: 0}
        for options in choices[start:]:
            accumulated = {}
            for subtotal, cost in remaining.items():
                for p, local in options.items():
                    target = subtotal + size(p)
                    candidate = cost + local
                    accumulated[target] = min(accumulated.get(target, candidate), candidate)
            remaining = accumulated
        result.append(remaining)
    return result


def independent_floor(prefix, choices, suffix, setup, spec, size=prefix_size):
    used = sum(map(size, prefix))
    partial = sum(choices[i][p] for i, p in enumerate(prefix))
    return min(max(lower_resources(used + count, setup, spec), cost + partial)
               for count, cost in suffix[len(prefix)].items())


def verify_frontier(result, choices, setup, spec, size=prefix_size):
    suffix = continuation_floors(choices, size)
    assert Fraction(*result["root_floor"]) == independent_floor((), choices, suffix, setup, spec, size)
    leaves = {tuple(case["prefixes"]) for case in result["tested"]}
    assert len(leaves) == len(result["tested"])
    subtrees = {tuple(node["prefix"]): Fraction(*node["lower"]) for node in result["frontier"]}
    assert len(subtrees) == len(result["frontier"])
    covered = 0
    for prefix, floor in subtrees.items():
        assert len(prefix) <= len(choices)
        assert all(p in choices[i] for i, p in enumerate(prefix))
        assert not any(prefix[:length] in subtrees for length in range(len(prefix)))
        assert floor == independent_floor(prefix, choices, suffix, setup, spec, size)
        covered += prod(len(options) for options in choices[len(prefix):])
    for leaf in leaves:
        assert len(leaf) == len(choices) and all(p in choices[i] for i, p in enumerate(leaf))
        if not any(leaf[:length] in subtrees for length in range(len(leaf) + 1)):
            covered += 1
    assert covered == prod(len(options) for options in choices)
    return covered, list(subtrees.values())


def verify_timed(leaf, choices, setup, group, spec, link, calendar, replay_all, *, mask_indices=None):
    if mask_indices is None:
        p, leases, selected = compile_program(setup, group, spec, link, leaf["prefixes"])
        path = "im2col" if setup["mode"] == "direct" else "winograd"
        for row, prefix, chosen in zip(group, leaf["prefixes"], selected, strict=True):
            assert sorted(row[path]["order"][:prefix]) == chosen
    else:
        masks = [mask_indices(action) for action in leaf["prefixes"]]
        p, leases, selected = compile_program(setup, group, spec, link, masks=masks)
        assert selected == masks
    assert leaf["selected"] == selected
    for tile in range(spec["tiles_per_input_pattern"], 2 * spec["tiles_per_input_pattern"]):
        j = tile % spec["tiles_per_input_pattern"]
        assert choices[j][leaf["prefixes"][j]] <= retained_path(p, tile, spec["token_ticks"])
    lower, edges = verify_bound(p, leaf["cycle"], spec)
    assert lower == Fraction(*leaf["lower"])
    witness = leaf["witness"]
    upper = None
    if witness is not None:
        check(p, witness, spec, calendar)
        upper = Fraction(witness["period"], witness["patterns"])
        assert upper == Fraction(*leaf["upper"]) and lower <= upper
    else:
        assert leaf["upper"] is None
    if replay_all:
        timeline, _, _ = replay(p, calendar, spec["token_ticks"], True)
        check_storage(p, timeline, setup["result_bytes"], link["raw_slots"])
        verify_receiver_storage(p, timeline, leases, spec["downstream_reservations"])
    return lower, upper, edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    saved = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    summary = []
    for (setup, group, spec, link, search), case in zip(cases(), saved["cases"], strict=True):
        assert json.loads(json.dumps(setup)) == case["setup"]
        assert case["tiles"] == [row["key"] for row in group]
        choices = verify_options(case["options"], setup, group, spec, link)
        covered, floors = verify_frontier(case, choices, setup, spec)
        assert len(case["tested"]) <= search["leaf_budget"]
        timed = {}
        edges = 0
        widest = tuple(0 for _ in group)
        largest = tuple(max(x) for x in choices)
        for leaf in case["tested"]:
            action = tuple(leaf["prefixes"])
            replay_all = action in (tuple(case["winner"]), widest, largest)
            lower, upper, checked = verify_timed(leaf, choices, setup, group, spec, link, search["calendar"],
                                                 replay_all)
            edges += checked
            timed[action] = (lower, upper)
            floors.append(lower)
        best = min((upper, action) for action, (_, upper) in timed.items() if upper is not None)
        assert (Fraction(*case["upper"]), tuple(case["winner"])) == best
        assert Fraction(*case["lower"]) == min(floors)
        summary.append(dict(setup=case["setup"], covered=covered, examined=len(timed), checked_edges=edges,
                            interval=[case["lower"], case["upper"]], root_floor=case["root_floor"],
                            winner=case["winner"], narrow_range=[0, sum(map(max, choices))],
                            wide=[str(t) for t in timed[widest]], maximal=[str(t) for t in timed[largest]],
                            optimal=case["lower"] == case["upper"]))
    (arg.directory / "audit.json").write_text(json.dumps({"settings": summary}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"settings": len(summary), "optimal": sum(x["optimal"] for x in summary)}), flush=True)


if __name__ == "__main__":
    main()
