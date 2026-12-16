"""Verify signed projection intervals, common precision safety and timing."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_budgeted_issues import filter_value, integer, round_independently
from audit_conv_credit_deletion import certify as certify_timing
from audit_conv_lend_period_witness import check as verify_lending
from audit_conv_shared_join import project
from audit_gemm_dual_receiver import verify_comparison
from audit_gemm_rms_observation_order import check_scan_leases
from audit_gemm_rms_periodic import exact_after_rms, spectrum
from audit_streamed_rms_receiver import linear, residual_branch, residual_inputs
from conv_shared_join import cohort_inputs
from gemm_dual_receiver_program import dual_stream
from gemm_heterogeneous_receiver import PROTOCOL, ROOT, load_inputs


LOGICAL = tuple(range(4))


def build_intervals(tiles, captures, family, channels, outputs, bits, numeric, spec, counts):
    p = tuple(numeric["gemm_positions"])
    lanes = numeric["range_lanes"]
    pattern = spec["projection_signs"]
    signs = [pattern[i % len(pattern)] for i in range(outputs)]
    source_weights = [sum(filter_value(c, o, 1, 1, family) * signs[o] for o in range(outputs))
                      for c in range(channels)]
    extrema = [[(min(source_weights[i:i + lanes]), max(source_weights[i:i + lanes]))
                for i in range(0, channels, lanes)]]
    signs = [q for q in signs for _ in p]
    boxes, exact = [], []
    for tile, source in zip(tiles, captures, strict=True):
        rows = [[integer(source[8 * c + location % 8][location // 8]) << 17 for c in range(channels)]
                for location in p]
        deltas = [round_independently(row, bits)[1] for row in rows]
        axis = []
        improved = []
        realized = []
        for box, vectors, values in ((tile["reference"], rows, tile["center"]),
                                     (tile["bounds"][-1], deltas, tile["actual"][-1])):
            physical = sum(sign * value for sign, value in zip(signs, values, strict=True))
            plain = [
                sum(min(q * a, q * b) for q, (a, b) in zip(signs, box, strict=True)),
                sum(max(q * a, q * b) for q, (a, b) in zip(signs, box, strict=True)),
            ]
            reference = sum(2 * sum(a * b for a, b in zip(row, source_weights, strict=True)) for row in vectors)
            # The constant residual adds to the reference, not the perturbation.
            shift = physical - reference
            if vectors is deltas:
                assert shift == 0
            bounded = project(vectors, extrema, lanes)
            lo = max(plain[0], shift + sum(a for a, _ in bounded))
            hi = min(plain[1], shift + sum(b for _, b in bounded))
            assert plain[0] <= lo <= physical <= hi <= plain[1]
            axis.append(plain)
            improved.append([lo, hi])
            realized.append(physical)
        boxes.append([axis, improved])
        exact.append(realized)
        counts["tighter_error_intervals"] += improved[1] != axis[1]
        counts["tighter_error_magnitude"] += max(map(abs, improved[1])) < max(map(abs, axis[1]))
        counts["stronger_reference_floor"] += max(improved[0][0], -improved[0][1], 0) > max(axis[0][0], -axis[0][1], 0)
    return boxes, exact


def independent_menu(tiles, boxes, visible, epsilon, eps_projection, parent, spec, counts):
    k = parent["tolerance_denominator"]
    projection_k = spec["projection_tolerance_denominator"]
    beta = Fraction(4 * k * k - 1, 4 * k**4)
    base = [x for tile in tiles for x in tile["center"]]
    rms_grants = [beta * sum(min(a * a, b * b) for a, b in tile["reference"] if a * b > 0) for tile in tiles]
    rms_costs = [sum(max(a * a, b * b) for a, b in tile["bounds"][-1]) for tile in tiles]
    axis, directional = [[0, 0, 0]], [[0, 0, 0]]
    grants = [[max(a, -b, 0) for (a, b), _ in (tile[which] for tile in boxes)] for which in range(2)]
    costs = [[projection_k * max(-a, b) for _, (a, b) in (tile[which] for tile in boxes)] for which in range(2)]
    rms_candidates = 0
    for mask in range(1, 16):
        narrow = {i for i in LOGICAL if mask & (1 << i)}
        outcome = [x + e for i, tile in enumerate(tiles) for x, e in zip(
            tile["center"], tile["actual"][-1 if i in narrow else 0], strict=True,
        )]
        rms_ok = exact_after_rms(base, outcome, epsilon, k)
        projection_ok = projection_k * sum(abs(visible[i][1]) for i in narrow) <= (
            eps_projection + sum(abs(ref) for ref, _ in visible)
        )
        counts["exact_joint_masks"] += rms_ok and projection_ok
        counts["rms_only_exact_masks"] += rms_ok and not projection_ok
        for observed in range(1, 16):
            observation_set = {i for i in LOGICAL if observed & (1 << i)}
            if not narrow <= observation_set:
                continue
            for early in range(16):
                initial = {i for i in LOGICAL if early & (1 << i)}
                if not initial <= observation_set:
                    continue
                available = [{j for j in observation_set if j <= i or j in initial} for i in LOGICAL]
                demanded = [{j for j in narrow if j <= i} for i in LOGICAL]
                rms_safe = all(sum(rms_costs[j] for j in pay) <= beta * epsilon + sum(rms_grants[j] for j in seen)
                               for pay, seen in zip(demanded, available, strict=True))
                if not rms_safe:
                    continue
                rms_candidates += 1
                for which, choices in enumerate((axis, directional)):
                    if all(sum(costs[which][j] for j in pay) <=
                           eps_projection + sum(grants[which][j] for j in seen)
                           for pay, seen in zip(demanded, available, strict=True)):
                        assert rms_ok and projection_ok
                        choices.append([mask, observed, early])
    assert {tuple(row) for row in axis} <= {tuple(row) for row in directional}
    return dict(axis=axis, directional=directional), rms_candidates


def check_projection_frame(program, depth):
    start = program.tile_boundaries[-2]
    assert program.events[start].parents == ((program.faces[-depth - 1][-1], 0),)
    assert len(program.faces[-1]) == 17
    nodes = program.events
    pack, = [i for i in range(start, len(nodes)) if nodes[i].kind == "project_pack"]
    summaries = [i for i, _ in nodes[pack].parents if nodes[i].kind == "project_tile"]
    assert len(summaries) == 4
    all_rows = [i for i in range(start, len(nodes)) if nodes[i].kind == "reduce_1"]
    rms_rows = [i for i in range(start, len(nodes)) if nodes[i].kind == "reduce_0"]
    assert len(all_rows) == len(rms_rows) == 16
    for i, j in zip(all_rows, rms_rows, strict=True):
        projection = [p for p, _ in nodes[i].parents if nodes[p].kind == "matrix"]
        rms = [p for p, _ in nodes[j].parents if nodes[p].kind == "matrix"]
        assert projection and projection == rms
    for tile, summary in enumerate(summaries):
        assert {(i, 0) for i in all_rows[4 * tile:4 * tile + 4]} <= set(nodes[summary].parents)
    end = program.faces[-1]
    for first, last in zip(end[:-1], end[1:], strict=True):
        mid, = [i for i, _ in nodes[last].parents if nodes[i].kind == "R"]
        assert (first, 0) in nodes[mid].parents
    last_token, = [i for i, _ in nodes[end[-1]].parents if nodes[i].kind == "R"]
    assert (pack, 0) in nodes[last_token].parents


def verify_hardware(report, parent, spec, actions, counts):
    replay = parent["replay"]
    short = dict(replay, tile_count=12)
    grids = []
    for depth, setting in zip(parent["frame_slots"], report, strict=True):
        slots = [depth, spec["converter_slots"]]
        assert setting["slots"] == slots
        comparison = {}
        for name, increment in (("equal_cost", 0), ("priced", spec["extra_directional_ticks"])):
            fee = parent["service"]["observation"] + increment
            timing = dict(parent, service=dict(parent["service"], observation=fee))
            rows = {}
            for action, row in zip(actions, setting[name], strict=True):
                assert action == tuple(row["action"])
                program = dual_stream(action, slots, short["tile_count"], timing, spec)
                check_projection_frame(program, depth)
                check_scan_leases(program, parent["service"]["input_slots"], action[2], fee)
                graph, size, link = spectrum(program, short)
                ratio = Fraction(*row["ratio"])
                certify_timing(graph, size, row["cycle"], row["potential"], ratio)
                assert row["link"] == link
                if increment:
                    early = comparison["equal_cost"][action]
                    assert max(link, ratio) >= max(early["link"], Fraction(*early["ratio"]))
                counts["hardware_graphs"] += 1
                counts["checked_arcs"] += len(graph)
                if row["witnesses"]:
                    counts["replayed_graphs"] += 1
                    assert set(row["witnesses"]) == set(replay["calendars"])
                    program = dual_stream(action, slots, replay["tile_count"], timing, spec)
                    for calendar, value in row["witnesses"].items():
                        if value is not None:
                            assert Fraction(value["period"], value["patterns"]) >= max(link, ratio)
                            counts["checked_events"] += verify_lending(program, value, replay, calendar)
                            counts["witnesses"] += 1
                rows[action] = row
            comparison[name] = rows
        grids.append(comparison)
    return grids


def compare(case, grids, timing, results):
    for archived, graph in zip(case["timing"], grids, strict=True):
        for calendar in timing["calendars"]:
            options = {}
            for condition, source, cost in (("axis", "axis", "equal_cost"),
                                            ("directional", "directional", "equal_cost"),
                                            ("directional_priced", "directional", "priced")):
                rows = [(action, LOGICAL) for action in case["menus"][source]]
                options[condition] = verify_comparison(archived[calendar][condition], rows,
                                                       graph[cost], calendar, results)
            floor, upper = options["axis"]
            low, attained = options["directional"]
            _, priced = options["directional_priced"]
            assert low <= floor
            assert upper is None or attained is not None and attained <= upper
            results["comparisons"] += 1
            results["directional_strict_win"] += attained is not None and attained < floor
            results["priced_strict_win"] += priced is not None and priced < floor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec, parent, numeric = load_inputs(raw)
    report = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    counts = Counter()
    details = {str(width): Counter() for width in parent["widths"]}
    pos = numeric["gemm_positions"]
    unit = 1 << (302 + numeric["rms_epsilon_power"])
    eps_projection = 1 << spec["projection_epsilon_power"]
    cases = []
    actions = set()
    for (_, n, group, _, _, captures, _), archived in zip(cohort_inputs(numeric), report["cohorts"], strict=True):
        assert (group["keys"], group["family"]) == (archived["keys"], archived["family"])
        channels, outputs = n["channels_per_band"], n["active_outputs"]
        biases = [residual_inputs(x, outputs, pos, numeric["residual_multiplier"]) for x in captures]
        counts["cohorts"] += 1
        for bits, case in zip(parent["widths"], archived["cases"], strict=True):
            assert case["bits"] == bits
            tiles = [residual_branch(linear(x, group["family"], channels, outputs, numeric["range_lanes"], pos, bits), b)
                     for x, b in zip(captures, biases, strict=True)]
            result = details[str(bits)]
            boxes, exact = build_intervals(tiles, captures, group["family"], channels, outputs, bits, numeric,
                                           spec, result)
            assert boxes == case["boxes"]
            epsilon = unit * sum(len(tile["center"]) for tile in tiles)
            menu, considered = independent_menu(tiles, boxes, exact, epsilon, eps_projection, parent, spec, result)
            assert menu == case["menus"]
            counts["rms_prefix"] += considered
            for policy, choices in menu.items():
                result[f"{policy}_actions"] += len(choices)
                result[f"{policy}_masks"] += len({choice[0] for choice in choices})
            cases.append(case)
            actions.update(map(tuple, menu["directional"]))
    assert counts["rms_prefix"] == report["counts"]["rms_prefix"]
    graphs = verify_hardware(report["hardware"], parent, spec, sorted(actions), counts)
    for case in cases:
        compare(case, graphs, parent["replay"], details[str(case["bits"])])
    audit = dict(counts=counts, totals=details)
    (directory / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
