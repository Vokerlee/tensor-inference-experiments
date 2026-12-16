"""Verify joint RMS prefix feasibility and fan-out resource certificates."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

from audit_conv_credit_deletion import certify as certify_timing
from audit_conv_lend_period_witness import check as verify_lending
from audit_gemm_rms_observation_order import check_scan_leases
from audit_gemm_rms_periodic import exact_after_rms, spectrum
from audit_streamed_rms_receiver import linear, residual_branch, residual_inputs
from conv_shared_join import cohort_inputs
from gemm_dual_receiver import PROTOCOL, ROOT, load_inputs
from gemm_dual_receiver_program import dual_stream


LOGICAL = tuple(range(4))


def admitted(resources, epsilon, k, counts):
    beta = Fraction(4 * k * k - 1, 4 * k**4)
    budget = beta * epsilon
    menus = {name: {(0, 0, 0): LOGICAL} for name in ("terminal", "fixed", "reordered", "detached")}
    certificates, opposed = {}, []
    for narrow in range(1, 16):
        used = {tile for tile in LOGICAL if narrow & (1 << tile)}
        actual = []
        for tiles in resources:
            original = [x for tile in tiles for x in tile["center"]]
            received = [x + e for i, tile in enumerate(tiles) for x, e in zip(
                tile["center"], tile["actual"][-1 if i in used else 0], strict=True,
            )]
            counts["exact_receiver_tests"] += 1
            actual.append(exact_after_rms(original, received, epsilon, k))
        certificates[narrow] = all(actual)
    powers, errors = [], []
    for tiles in resources:
        power, error = [], []
        for tile in tiles:
            lower = 0
            upper = 0
            for (a, b), (u, v), center, delta in zip(
                tile["reference"], tile["bounds"][-1], tile["center"], tile["actual"][-1], strict=True,
            ):
                assert a <= center <= b and u <= delta <= v
                lower += min(a * a, b * b) if a * b > 0 else 0
                upper += max(u * u, v * v)
            power.append(beta * lower)
            error.append(upper)
        powers.append(power)
        errors.append(error)
    for narrow in range(1, 16):
        used = {i for i in LOGICAL if (narrow >> i) & 1}
        for observed in range(1, 16):
            seen = {i for i in LOGICAL if (observed >> i) & 1}
            if not used <= seen:
                continue
            delta = [[(error[i] if i in used else 0) - (power[i] if i in seen else 0) for i in LOGICAL]
                     for power, error in zip(powers, errors, strict=True)]
            if any(sum(vector) > budget for vector in delta):
                continue
            assert certificates[narrow]
            key = narrow, observed, 0
            menus["terminal"][key] = LOGICAL
            first, second = [set(order for order in permutations(LOGICAL)
                                 if max(sum(vector[i] for i in order[:j]) for j in range(1, 5)) <= budget)
                             for vector in delta]
            if first and second and not first & second:
                opposed.append([narrow, observed])
            if LOGICAL in first & second:
                menus["fixed"][key] = LOGICAL
                menus["detached"][key] = LOGICAL
            for order in sorted(first & second):
                key = (sum((tile in used) << i for i, tile in enumerate(order)),
                       sum((tile in seen) << i for i, tile in enumerate(order)), 0)
                menus["reordered"].setdefault(key, order)
            for ahead in range(1, 16):
                collected = {i for i in LOGICAL if (ahead >> i) & 1}
                if not collected <= seen:
                    continue
                check = [
                    all(sum(error[j] for j in used if j <= i)
                        <= budget + sum(power[j] for j in seen if j <= i or j in collected) for i in LOGICAL)
                    for power, error in zip(powers, errors, strict=True)
                ]
                counts["detached_prefix_pairs"] += 1
                if all(check):
                    menus["detached"][narrow, observed, ahead] = LOGICAL
    expected = {name: [[list(key), list(order)] for key, order in sorted(rows.items())]
                for name, rows in menus.items()}
    return expected, opposed


def verify_frame(program, depth, width):
    start = program.tile_boundaries[-2]
    nodes = program.events
    previous_return = program.faces[-depth - 1][-1]
    assert nodes[start].kind == "frame" and nodes[start].parents == ((previous_return, 0),)
    left = program.faces[-1]
    assert len(left) == width * 2 and left[-1] == len(nodes) - 1
    for a, b in zip(left[:-1], left[1:], strict=True):
        mid, = [index for index, _ in nodes[b].parents if nodes[index].kind == "R"]
        assert (a, 0) in nodes[mid].parents
    references = []
    for path in range(2):
        reductions = [i for i in range(start, len(nodes)) if nodes[i].kind == f"reduce_{path}"]
        scale, = [i for i in range(start, len(nodes)) if nodes[i].kind == f"scale_{path}"]
        assert {(i, 0) for i in reductions} <= set(nodes[scale].parents)
        references.append([index for row in reductions for index, _ in nodes[row].parents if nodes[index].kind == "matrix"])
    assert len(references[0]) == width and references[0] == references[1]


def hardware_rows(hardware, parent, spec, actions, counts):
    timing = parent["replay"]
    row_grids = []
    short = dict(timing, tile_count=12)
    for depth, setting in zip(parent["frame_slots"], hardware, strict=True):
        slots = [depth, spec["converter_slots"]]
        assert setting["slots"] == slots
        grid = {}
        for action, row in zip(actions, setting["rows"], strict=True):
            assert tuple(row["action"]) == action
            program = dual_stream(action, slots, short["tile_count"], parent, spec)
            verify_frame(program, depth, 16)
            check_scan_leases(program, parent["service"]["input_slots"], action[2], parent["service"]["observation"])
            graph, size, link = spectrum(program, short)
            ratio = Fraction(*row["ratio"])
            certify_timing(graph, size, row["cycle"], row["potential"], ratio)
            assert link == row["link"]
            counts["hardware_graphs"] += 1
            counts["verified_arcs"] += len(graph)
            if row["witnesses"]:
                counts["replayed_graphs"] += 1
                assert set(row["witnesses"]) == set(timing["calendars"])
                program = dual_stream(action, slots, timing["tile_count"], parent, spec)
                for calendar, result in row["witnesses"].items():
                    if result is not None:
                        assert Fraction(result["period"], result["patterns"]) >= max(link, ratio)
                        counts["witness_events"] += verify_lending(program, result, timing, calendar)
                        counts["witnesses"] += 1
            grid[action] = row
        row_grids.append(grid)
    return row_grids


def verify_comparison(item, menu, rows, calendar, counts):
    floors = {}
    found = {}
    for action, order in menu:
        row = rows[tuple(action)]
        key = tuple(action), tuple(order)
        floors[key] = max(row["link"], Fraction(*row["ratio"]))
        witness = row["witnesses"].get(calendar)
        if witness is not None:
            found[key] = Fraction(witness["period"], witness["patterns"])
    low = min(floors.values())
    assert low == Fraction(*item["lower"])
    if not found:
        assert item["attained"] is None and item["choice"] is None
        assert all(rows[key[0]]["witnesses"] for key in floors)
        return low, None
    optimum = min(found.values())
    key = tuple(item["choice"][0]), tuple(item["choice"][1])
    assert optimum == Fraction(*item["attained"]) == found[key]
    for candidate, value in floors.items():
        if value < optimum:
            assert rows[candidate[0]]["witnesses"]
    counts["intervals_at_lower_bound"] += low == optimum
    return low, optimum


def compare_timing(case, hardware, timing, counts):
    assert set(case["menus"]) == {"terminal", "fixed", "reordered", "detached"}
    for setting, data in zip(hardware, case["timing"], strict=True):
        for calendar in timing["calendars"]:
            stats = {name: verify_comparison(data[calendar][name], menu, setting, calendar, counts)
                     for name, menu in case["menus"].items()}
            lower, upper = stats["fixed"]
            counts["timing_comparisons"] += 1
            for policy in ("terminal", "reordered", "detached"):
                new, achieved = stats[policy]
                assert new <= lower
                if upper is not None:
                    assert achieved is not None and achieved <= upper
                counts[f"{policy}_strict_win"] += achieved is not None and achieved < lower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec, parent, numeric = load_inputs(raw)
    report = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    params = parent["tolerance_denominator"]
    counts = Counter()
    cases = []
    actions = set()
    pos = numeric["gemm_positions"]
    epsilon = 1 << (302 + numeric["rms_epsilon_power"])
    for (_, n, group, _, _, captures, _), saved in zip(cohort_inputs(numeric), report["cohorts"], strict=True):
        assert (group["keys"], group["family"]) == (saved["keys"], saved["family"])
        channels, outputs = n["channels_per_band"], n["active_outputs"]
        biases = [residual_inputs(x, outputs, pos, numeric["residual_multiplier"]) for x in captures]
        counts["cohorts"] += 1
        for bits, case in zip(parent["widths"], saved["cases"], strict=True):
            assert bits == case["bits"]
            rows = [linear(x, group["family"], channels, outputs, numeric["range_lanes"], pos, bits) for x in captures]
            branches = [[residual_branch(row, [sign * u for u in bias]) for row, bias in zip(rows, biases, strict=True)]
                        for sign in (1, -1)]
            regularizer = epsilon * sum(len(row["center"]) for row in rows)
            expected, opposed = admitted(branches, regularizer, params, counts)
            assert expected == case["menus"] and opposed == case["blocked"]
            counts[f"captured_incompatible_masks_{bits}"] += len(opposed)
            cases.append(case)
    ctrl = spec["control"]
    control = [[dict(center=[value], reference=[(value, value)], bounds=[[(0, 0)], [(error, error)]],
                     actual=[[0], [error]]) for value, error in zip(values, ctrl["narrow_delta"], strict=True)]
               for values in ctrl["reference"]]
    planted, opposing = admitted(control, ctrl["epsilon_mass"], params, counts)
    assert [3, 3] in opposing
    assert [[3, 3, 2], list(LOGICAL)] in planted["detached"]
    assert planted == report["control"]["menus"] and opposing == report["control"]["blocked"]
    counts["control_incompatible_masks"] = len(opposing)
    for case in cases + [report["control"]]:
        actions.update(tuple(action) for candidates in case["menus"].values() for action, _ in candidates)
    grids = hardware_rows(report["hardware"], parent, spec, sorted(actions), counts)
    numerical = {}
    for bits in parent["widths"]:
        details = Counter()
        for case in cases:
            if case["bits"] == bits:
                compare_timing(case, grids, parent["replay"], details)
        numerical[str(bits)] = details
    control_counts = Counter()
    compare_timing(report["control"], grids, parent["replay"], control_counts)
    result = dict(counts=counts, totals=numerical, control=control_counts)
    (directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
