"""Compare terminal and executable joint precision masks at a tensor fan-out."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

from conv_budgeted_issues import weights
from conv_credit_cycle_bound import ROOT, cycle_certificate, encode, periodic_edges
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_shared_join import cohort_inputs
from gemm_dual_receiver_program import dual_stream
from gemm_rms_periodic import numerics
from gemm_rms_wide_observation import PAIRS
from streamed_rms_receiver import Tile, observed_moments


PROTOCOL = ROOT / "data/gemm-dual-receiver-20261216/protocol.json"
CANONICAL = tuple(range(4))
ORDERS = tuple(permutations(CANONICAL))


def load_inputs(raw):
    spec = json.loads(raw)
    inherited = (ROOT / spec["parent_protocol"]).read_bytes()
    assert sha256(inherited).hexdigest() == spec["parent_protocol_sha256"]
    parent = json.loads(inherited)
    numeric = json.loads((ROOT / parent["numerical_protocol"]).read_bytes())
    return spec, parent, numeric


def synthetic(control):
    branches = []
    for values in control["reference"]:
        tiles = []
        for value, error in zip(values, control["narrow_delta"], strict=True):
            tiles.append(Tile((), (0,), (value,), ((value, value),), (((0, 0),), ((error, error),)),
                              ((0,), (error,))))
        branches.append(tiles)
    return branches


def budgets(branches, epsilon, k):
    gain = 4 * k * k - 1
    result = []
    for tiles in branches:
        moments = [observed_moments(tile) for tile in tiles]
        result.append((gain * epsilon, [gain * e for e, _ in moments],
                       [4 * k**4 * bounds[-1][0] for _, bounds in moments]))
    return result


def predicate(resource, narrow, observations, order, early=0):
    initial, energy, errors = resource
    balance = initial + sum(energy[i] for i in CANONICAL if early & (1 << i))
    for i in order:
        bit = 1 << i
        if (observations ^ early) & bit:
            balance += energy[i]
        if narrow & bit:
            balance -= errors[i]
            if balance < 0:
                return False
    return True


def physical(mask, order):
    return sum(1 << i for i, tile in enumerate(order) if mask & (1 << tile))


def action_menus(resources):
    menus = {key: {(0, 0, 0): CANONICAL} for key in ("terminal", "fixed", "reordered", "detached")}
    incompatible = []
    for narrow, observed in PAIRS:
        if not narrow:
            continue
        if any(initial + sum(credit[i] for i in CANONICAL if observed & (1 << i))
               < sum(cost[i] for i in CANONICAL if narrow & (1 << i))
               for initial, credit, cost in resources):
            continue
        plain = narrow, observed, 0
        menus["terminal"][plain] = CANONICAL
        first, second = [set(order for order in ORDERS if predicate(branch, narrow, observed, order))
                         for branch in resources]
        common = first & second
        if first and second and not common:
            incompatible.append(plain[:2])
        for order in sorted(common):
            permuted = physical(narrow, order), physical(observed, order), 0
            menus["reordered"].setdefault(permuted, order)
        if CANONICAL in common:
            menus["fixed"][plain] = CANONICAL
            menus["detached"][plain] = CANONICAL
        for earlier in range(1, 16):
            if earlier & observed == earlier and all(
                predicate(resource, narrow, observed, CANONICAL, earlier) for resource in resources
            ):
                menus["detached"][narrow, observed, earlier] = CANONICAL
    result = {name: [[action, order] for action, order in sorted(options.items())]
              for name, options in menus.items()}
    return result, incompatible


def build(action, slots, parent, spec):
    program = dual_stream(action, slots, 12, parent, spec)
    ticks = parent["replay"]["token_ticks"]
    nodes, lengths, edges = periodic_edges(program, 1, ticks)
    cap, route, potentials, _ = cycle_certificate(edges, len(nodes))
    link = sum(time for node, time in zip(nodes, lengths, strict=True) if node.kind in ("F", "R"))
    return dict(action=action, ratio=encode(cap), link=link, cycle=route, potential=potentials, witnesses={})


def replay(item, slots, parent, spec):
    timing = parent["replay"]
    program = dual_stream(item["action"], slots, timing["tile_count"], parent, spec)
    for calendar in timing["calendars"]:
        completed, _, _ = evaluate(program, calendar, timing["token_ticks"], lending=True)
        item["witnesses"][calendar] = find(program, completed, timing, calendar)


def best(candidates, graph, slots, calendar, spec, parent):
    rows = []
    for action, order in candidates:
        item = graph[action]
        rows.append((max(item["link"], Fraction(*item["ratio"])), action, order))
    rows.sort()
    minimum = rows[0][0]
    top = None
    for lower, action, order in rows:
        if top is not None and lower >= top[0]:
            break
        item = graph[action]
        if not item["witnesses"]:
            replay(item, slots, parent, spec)
        witness = item["witnesses"][calendar]
        if witness is not None:
            value = Fraction(witness["period"], witness["patterns"])
            if top is None or value < top[0]:
                top = value, action, order
    if top is None:
        return dict(lower=encode(minimum), attained=None, choice=None)
    return dict(lower=encode(minimum), attained=encode(top[0]), choice=[*top[1:]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec, parent, numeric = load_inputs(raw)
    k = parent["tolerance_denominator"]
    cohorts = []
    for _, n, group, _, _, captures, _ in cohort_inputs(numeric):
        source = dict(captures=captures, outputs=n["active_outputs"],
                      weights=weights(n["channels_per_band"], n["active_outputs"], group["family"]))
        cases = []
        for bits in parent["widths"]:
            plus, addends = numerics(source, numeric, bits)
            minus, _ = numerics(source, dict(numeric, residual_multiplier=-numeric["residual_multiplier"]), bits)
            menus, blocked = action_menus(budgets((plus, minus), sum(addends), k))
            cases.append(dict(bits=bits, menus=menus, blocked=blocked, timing=[]))
        cohorts.append(dict(keys=group["keys"], family=group["family"], cases=cases))
    control = spec["control"]
    menus, blocked = action_menus(budgets(synthetic(control), control["epsilon_mass"], k))
    planted = dict(menus=menus, blocked=blocked, timing=[])
    cases = [case for group in cohorts for case in group["cases"]] + [planted]
    actions = sorted({action for case in cases for opts in case["menus"].values() for action, _ in opts})
    hardware = []
    for frames in parent["frame_slots"]:
        slots = frames, spec["converter_slots"]
        rows = {action: build(action, slots, parent, spec) for action in actions}
        hardware.append(dict(slots=slots, rows=list(rows.values())))
        for case in cases:
            case["timing"].append({calendar: {name: best(menu, rows, slots, calendar, spec, parent)
                                             for name, menu in case["menus"].items()}
                                   for calendar in parent["replay"]["calendars"]})
    report = dict(protocol_sha256=sha256(raw).hexdigest(), hardware=hardware, cohorts=cohorts, control=planted)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"graphs": len(actions) * len(hardware),
                      "replayed_settings": sum(bool(item["witnesses"]) for h in hardware for item in h["rows"])}),
          flush=True)


if __name__ == "__main__":
    main()
