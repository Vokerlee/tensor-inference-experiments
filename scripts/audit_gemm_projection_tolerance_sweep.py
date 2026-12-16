"""Rebuild every projection threshold and verify new schedule witnesses."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from audit_conv_lend_period_witness import check as verify_lending
from gemm_dual_receiver_program import dual_stream
from gemm_projection_tolerance_sweep import PROTOCOL, ROOT, load_inputs
from gemm_rms_wide_observation import PAIRS, load_inputs as load_rms


def receiver_bottlenecks(spec, parent, cohorts):
    source = (ROOT / spec["rms_control_protocol"]).read_bytes()
    assert sha256(source).hexdigest() == spec["rms_control_protocol_sha256"]
    _, same_rms, oracle = load_rms(source)
    assert same_rms == parent
    evidence = ROOT / spec["rms_control_evidence"]
    assert sha256(evidence.read_bytes()).hexdigest() == spec["rms_control_evidence_sha256"]
    with ZipFile(evidence) as archive:
        rms = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert rms["protocol_sha256"] == spec["rms_control_protocol_sha256"]
    details = {str(width): Counter() for width in parent["widths"]}
    for saved, terminal, exact in zip(cohorts, rms["cohorts"], oracle["cohorts"], strict=True):
        assert saved["keys"] == terminal["keys"] == exact["keys"]
        assert saved["family"] == terminal["family"] == exact["family"]
        for case, pooled, truth in zip(saved["cases"], terminal["cases"], exact["cases"], strict=True):
            assert case["bits"] == pooled["bits"] == truth["bits"]
            detail = details[str(case["bits"])]
            affected = 0
            for tile, (axis, directed) in enumerate(case["boxes"]):
                raw, changed = axis[0], directed[0]
                bound_decreases = max(map(abs, directed[1])) < max(map(abs, axis[1]))
                floor_increases = max(changed[0], -changed[1], 0) > max(raw[0], -raw[1], 0)
                if bound_decreases or floor_increases:
                    affected |= 1 << tile
            detail["cohorts_with_projection_improvement"] += bool(affected)
            detail["tiles_with_projection_improvement"] += affected.bit_count()
            detail["joint_actions_using_improved_tiles"] += sum(bool(n & affected) for n, _, _ in case["menus"]["directional"])
            rms_masks = {PAIRS[i][0] for i in pooled["allowed"]["terminal"]}
            detail["rms_terminal_masks_using_improved_tiles"] += sum(bool(n & affected) for n in rms_masks)
            detail["exact_rms_masks_using_improved_tiles"] += sum(bool(n & affected) for n in truth["masks"]["exact"])
    return details


def independent_events(case, epsilon, upper):
    preimages = ({}, {})
    assert case["menus"]["axis"] == case["menus"]["directional"]
    for action in case["menus"]["directional"]:
        mask, observed, early = action
        pays = {i for i in range(4) if mask & (1 << i)}
        known = {i for i in range(4) if observed & (1 << i)}
        advanced = {i for i in range(4) if early & (1 << i)}
        assert pays <= known and advanced <= known
        for variant in range(2):
            budget, cost = [], []
            for tile in case["boxes"]:
                (rlo, rhi), (elo, ehi) = tile[variant]
                budget.append(min(abs(rlo), abs(rhi)) if rlo * rhi > 0 else 0)
                cost.append(max(abs(elo), abs(ehi)))
            threshold = max(
                Fraction(sum(cost[j] for j in pays if j <= i),
                         epsilon + sum(budget[j] for j in known if j <= i or j in advanced))
                for i in range(4)
            )
            assert 0 <= threshold <= upper
            preimages[variant][tuple(action)] = threshold
    expected = [[list(action), [preimages[0][action].numerator, preimages[0][action].denominator],
                 [preimages[1][action].numerator, preimages[1][action].denominator]]
                for action in map(tuple, case["menus"]["directional"])]
    return preimages, expected


def certify_added(old, new, slots, parent, receiver, counts):
    timing = parent["replay"]
    rows = {tuple(row["action"]): row for row in old}
    for addition in new:
        action = tuple(addition["action"])
        row = rows[action]
        assert not row["witnesses"]
        row["witnesses"] = addition["witnesses"]
        assert set(row["witnesses"]) == set(timing["calendars"])
        floor = max(row["link"], Fraction(*row["ratio"]))
        program = dual_stream(action, slots, timing["tile_count"], parent, receiver)
        counts["new_replay_graphs"] += 1
        for calendar, result in row["witnesses"].items():
            if result is None:
                counts["no_schedule_found"] += 1
                continue
            assert Fraction(result["period"], result["patterns"]) >= floor
            counts["new_periodic_events"] += verify_lending(program, result, timing, calendar)
            counts["new_verified_schedules"] += 1
    return rows


def verify_period(row, actions, grid, calendar):
    floors = {a: max(grid[a]["link"], Fraction(*grid[a]["ratio"])) for a in actions}
    cap = min(floors.values())
    assert cap == Fraction(*row["lower"])
    witnessed = {}
    for action in actions:
        item = grid[action]["witnesses"].get(calendar)
        if item is not None:
            witnessed[action] = Fraction(item["period"], item["patterns"])
    if not witnessed:
        assert row["attained"] is None and row["action"] is None
        assert all(grid[action]["witnesses"] for action in actions)
        return cap, None
    ceiling = min(witnessed.values())
    assert ceiling == Fraction(*row["attained"]) == witnessed[tuple(row["action"])]
    for action, bound in floors.items():
        if bound < ceiling:
            assert grid[action]["witnesses"]
    return cap, ceiling


def flag_cell(stats, context, sizes, axis, directional, costed):
    numeric = sizes["directional"] > sizes["axis"]
    low, high = axis
    other_low, other_high = directional
    costly_low, costly_high = costed
    assert other_low <= low and costly_low >= other_low
    assert high is None or other_high is not None and other_high <= high
    benefit = other_high is not None and other_high < low
    paid = costly_high is not None and costly_high < low
    matched = numeric and low == high == other_low == other_high
    stats["cells"] += 1
    for label, value in (("expanded_menu", numeric), ("strict_directional_win", benefit), ("strict_priced_win", paid),
                         ("pruned_by_price", benefit and high is not None and high <= costly_low),
                         ("equal_certified_period_despite_expansion", matched)):
        stats[label] += value
        if value:
            context.add(label)


def verify_cohort(case, parent_case, old_depth, calendars, rows, eps, upper, counts):
    (axis, direction), expected = independent_events(parent_case, eps, upper)
    assert expected == case["thresholds"]
    points = sorted({Fraction(0), upper, *axis.values(), *direction.values()})
    counts["threshold_points"] += len(points)
    statistics = Counter()
    contexts = {cal: set() for cal in calendars}
    for point, archived in zip(points, case["frontier"], strict=True):
        assert point == Fraction(*archived["tolerance"])
        selected = {
            "axis": {action for action, bound in axis.items() if bound <= point},
            "directional": {action for action, bound in direction.items() if bound <= point},
        }
        assert selected["axis"] <= selected["directional"]
        assert archived["sizes"] == {key: len(value) for key, value in selected.items()}
        for calendar in calendars:
            detail = archived["service"][calendar]
            conditions = {}
            for name in ("axis", "directional", "directional_priced"):
                actions = selected["axis"] if name == "axis" else selected["directional"]
                which = "priced" if name == "directional_priced" else "equal_cost"
                conditions[name] = verify_period(detail[name], actions, rows[which], calendar)
                counts["checked_service_bounds"] += 1
                if point == upper:
                    prior = parent_case["timing"][old_depth][calendar][name]
                    assert prior["lower"] == detail[name]["lower"]
                    assert prior["attained"] == detail[name]["attained"]
            if point < upper:
                flag_cell(statistics, contexts[calendar], archived["sizes"], conditions["axis"],
                          conditions["directional"], conditions["directional_priced"])
    exposed = Counter(label for labels in contexts.values() for label in labels)
    return statistics, exposed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    receiver, parent, old = load_inputs(raw)
    timing = parent["replay"]
    eps = 1 << receiver["projection_epsilon_power"]
    upper = Fraction(1, receiver["projection_tolerance_denominator"])
    priced = dict(parent, service=dict(parent["service"],
                  observation=parent["service"]["observation"] + receiver["extra_directional_ticks"]))
    detail = {str(width): dict(cells=Counter(), contexts=Counter()) for width in parent["widths"]}
    counts = Counter()
    for old_depth, settings in enumerate(old["hardware"]):
        slots = settings["slots"]
        report = json.loads(gzip.decompress((directory / f"frames-{slots[0]}.json.gz").read_bytes()))
        assert report["slots"] == slots and report["protocol_sha256"] == sha256(raw).hexdigest()
        rows = {
            cost: certify_added(settings[cost], report["replays"][cost], slots, mode, receiver, counts)
            for cost, mode in (("equal_cost", parent), ("priced", priced))
        }
        for cohort, archive in zip(old["cohorts"], report["cohorts"], strict=True):
            assert (cohort["keys"], cohort["family"]) == (archive["keys"], archive["family"])
            for baseline, case in zip(cohort["cases"], archive["cases"], strict=True):
                assert baseline["bits"] == case["bits"]
                stats, exposed = verify_cohort(case, baseline, old_depth, timing["calendars"], rows, eps, upper, counts)
                detail[str(case["bits"])]["cells"].update(stats)
                detail[str(case["bits"])]["contexts"].update(exposed)
                counts["cohort_width_frame_settings"] += 1
    result = dict(counts=counts, totals=detail, rms_bottlenecks=receiver_bottlenecks(json.loads(raw), parent, old["cohorts"]))
    (directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
