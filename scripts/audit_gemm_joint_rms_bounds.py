"""Verify joint RMS enclosures, observation menus and attained mixed schedules."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_budgeted_issues import filter_value, integer, round_independently
from audit_conv_credit_deletion import certify as certify_timing
from audit_conv_lend_period_witness import check as verify_lending
from audit_conv_shared_join import project
from audit_gemm_dual_receiver import verify_comparison
from audit_gemm_heterogeneous_receiver import check_projection_frame
from audit_gemm_rms_observation_order import check_scan_leases
from audit_gemm_rms_periodic import exact_after_rms, spectrum
from audit_streamed_rms_receiver import linear, residual_branch, residual_inputs
from conv_shared_join import cohort_inputs
from gemm_dual_receiver_program import dual_stream
from gemm_joint_rms_bounds import PROTOCOL, load_inputs


LOGICAL = tuple(range(4))
VERIFIED_VARIANTS = ("axis", "reference", "rotated_error", "diameter", "coarse_joint", "fine_axis", "fine_joint")


def independent_basis():
    return [[(-1)**((i & j).bit_count()) for j in range(4)] for i in range(4)]


def small_boxes(vectors, matrix, lanes):
    extrema = [[(min(row[i:i + lanes]), max(row[i:i + lanes])) for i in range(0, len(row), lanes)]
               for row in matrix]
    return project(vectors, extrema, lanes)


def square_bounds(intervals, offset):
    lower = upper = 0
    for (a, b), z in zip(intervals, offset, strict=True):
        a, b = a + z, b + z
        upper += max(a * a, b * b)
        if a * b > 0:
            lower += min(a * a, b * b)
    return lower, upper


def gram(matrix, lanes):
    columns = list(zip(*matrix, strict=True))
    result = []
    for first in range(0, len(columns), lanes):
        group = columns[first:first + lanes]
        dot = [[sum(x * y for x, y in zip(a, b, strict=True)) for b in group] for a in group]
        squared = [dot[i][i] for i in range(len(group))]
        squared_distance = max(squared[i] + squared[j] - 2 * dot[i][j]
                               for i, j in product(range(len(group)), repeat=2))
        result.append((squared, dot, squared_distance))
    return result


def verify_diameter(rows, grams, lanes, counts):
    result = 0
    for row in rows:
        group_upper, group_weights = [], []
        for i, (squared, dot, distance) in enumerate(grams):
            part = row[lanes * i:lanes * (i + 1)]
            large = sum(x for x in part if x > 0)
            small = -sum(x for x in part if x < 0)
            if large + small == 0:
                continue
            if large < small:
                large, small = small, large
            cap = (large * small * distance +
                   (large - small) * (large * max(squared) - small * min(squared)))
            exact = max(large * large * u + small * small * v - 2 * large * small * dot[a][b]
                        for a, u in enumerate(squared) for b, v in enumerate(squared))
            assert exact <= cap
            counts["atom_checked_group_bounds"] += 1
            group_upper.append(cap)
            group_weights.append(2**((large + small - 1).bit_length()))
        unweighted = len(group_upper) * sum(group_upper)
        weighted = sum(group_weights) * sum((value + w - 1) // w
                                             for value, w in zip(group_upper, group_weights, strict=True))
        result += min(unweighted, weighted)
    return 16 * result


def reconstruct(tiles, biases, captures, family, channels, bits, numeric, spec, counts):
    matrix = [[filter_value(c, o, 1, 1, family) for c in range(channels)] for o in LOGICAL]
    h = independent_basis()
    transformed = [[sum(sign * value for sign, value in zip(basis, column, strict=True))
                    for column in zip(*matrix, strict=True)] for basis in h]
    coarse, fine = numeric["range_lanes"], spec["fine_group_lanes"]
    grams = {lanes: gram(matrix, lanes) for lanes in (coarse, fine)}
    pos = numeric["gemm_positions"]
    assert len(pos) == 4
    output = []
    for tile, source, bias in zip(tiles, captures, biases, strict=True):
        rows = [[integer(source[8 * c + p % 8][p // 8]) << 17 for c in range(channels)] for p in pos]
        delta = [round_independently(row, bits)[1] for row in rows]
        shifted = [sum(basis[o] * bias[4 * o + j] for o in LOGICAL) for basis in h for j in LOGICAL]
        lower, _ = square_bounds(tile["reference"], [0] * 16)
        _, error = square_bounds(tile["bounds"][-1], [0] * 16)
        axis = 4 * lower, 4 * error
        lower, _ = square_bounds(small_boxes(rows, matrix, fine), bias)
        _, error = square_bounds(small_boxes(delta, matrix, fine), [0] * 16)
        fine_axis = 4 * lower, 4 * error
        result = {}
        for lanes in (coarse, fine):
            lo, _ = square_bounds(small_boxes(rows, transformed, lanes), shifted)
            _, hi = square_bounds(small_boxes(delta, transformed, lanes), [0] * 16)
            result[lanes] = lo, hi, verify_diameter(delta, grams[lanes], lanes, counts)
        coarse_ref, coarse_rot, coarse_diam = result[coarse]
        fine_ref, fine_rot, fine_diam = result[fine]
        combined = max(axis[0], coarse_ref), min(axis[1], coarse_rot, coarse_diam)
        record = dict(axis=list(axis), fine_axis=list(fine_axis),
                      reference=[max(axis[0], coarse_ref), axis[1]],
                      rotated_error=[axis[0], min(axis[1], coarse_rot)],
                      diameter=[axis[0], min(axis[1], coarse_diam)], coarse_joint=list(combined),
                      fine_joint=[max(combined[0], fine_axis[0], fine_ref),
                                  min(combined[1], fine_axis[1], fine_rot, fine_diam)])
        truth_energy = 4 * sum(x * x for x in tile["center"])
        truth_error = 4 * sum(x * x for x in tile["actual"][-1])
        assert all(lo <= truth_energy and hi >= truth_error for lo, hi in record.values())
        output.append(record)
    return output


def class_control(tiles, biases, captures, family, channels, bits, numeric, spec, counts):
    columns = [tuple(filter_value(c, o, 1, 1, family) for o in LOGICAL) for c in range(channels)]
    classes = set(columns)
    if family == "signed":
        assert len(classes) == 4
        assert all(tuple(-v for v in column) in classes for column in classes)
        assert len({tuple(map(abs, column)) for column in classes}) == 1
    else:
        assert len(classes) == 1
    for lanes in (numeric["range_lanes"], spec["fine_group_lanes"]):
        assert all(set(columns[i:i + lanes]) == classes for i in range(0, channels, lanes))
    counts[f"{family}_cohorts_checked_for_column_classes"] += 1
    exact = []
    for tile, source, bias in zip(tiles, captures, biases, strict=True):
        rows = [[integer(source[8 * c + p % 8][p // 8]) << 17 for c in range(channels)]
                for p in numeric["gemm_positions"]]
        residuals = [round_independently(row, bits)[1] for row in rows]
        result = []
        for inputs in (rows, residuals):
            moments = []
            for row in inputs:
                summation = defaultdict(int)
                for column, value in zip(columns, row, strict=True):
                    summation[column] += value
                moments.append(summation)
            result.append([2 * sum(column[o] * mass for column, mass in row.items())
                           for o in LOGICAL for row in moments])
        reference = [x + b for x, b in zip(result[0], bias, strict=True)]
        assert reference == tile["center"] and result[1] == tile["actual"][-1]
        exact.append((sum(x * x for x in reference), sum(x * x for x in result[1])))
    return exact


def admit(bounds, projected, tiles, epsilon, parent, receiver, counts):
    k = parent["tolerance_denominator"]
    beta = Fraction(4 * k * k - 1, 4 * k**4)
    anchor = 1 << receiver["projection_epsilon_power"]
    projection_k = receiver["projection_tolerance_denominator"]
    s = receiver["projection_signs"]
    signs = [s[i % len(s)] for i in LOGICAL for _ in LOGICAL]
    physical_projection = [(sum(x * w for x, w in zip(tile["center"], signs, strict=True)),
                            sum(e * w for e, w in zip(tile["actual"][-1], signs, strict=True))) for tile in tiles]
    ref = [x for tile in tiles for x in tile["center"]]
    certified = {name: [] for name in VERIFIED_VARIANTS}
    menus = {name: [[0, 0, 0]] for name in ("axis", "coarse_joint", "fine_joint")}
    exact_rms = set()
    for mask in range(16):
        narrow = {j for j in LOGICAL if mask & (1 << j)}
        true = [x + e for j, tile in enumerate(tiles) for x, e in zip(
            tile["center"], tile["actual"][-1 if j in narrow else 0], strict=True,
        )]
        rms = exact_after_rms(ref, true, epsilon, k)
        if rms:
            exact_rms.add(mask)
        projection = (projection_k * sum(abs(physical_projection[j][1]) for j in narrow) <=
                      anchor + sum(abs(x) for x, _ in physical_projection))
        for name in VERIFIED_VARIANTS:
            if sum(bounds[j][name][1] for j in narrow) <= beta * (4 * epsilon + sum(x[name][0] for x in bounds)):
                assert rms
                certified[name].append(mask)
        if not narrow:
            continue
        for obs in range(1, 16):
            observed = {j for j in LOGICAL if obs & (1 << j)}
            if not narrow <= observed:
                continue
            for early in range(16):
                initial = {j for j in LOGICAL if early & (1 << j)}
                if not initial <= observed:
                    continue
                seen = [{j for j in observed if j <= i or j in initial} for i in LOGICAL]
                spent = [{j for j in narrow if j <= i} for i in LOGICAL]
                safe_projection = all(
                    projection_k * sum(max(map(abs, projected[j][1][1])) for j in pay)
                    <= anchor + sum(max(projected[j][1][0][0], -projected[j][1][0][1], 0) for j in know)
                    for know, pay in zip(seen, spent, strict=True)
                )
                if not safe_projection:
                    continue
                assert projection
                counts["causal_projection_plans"] += 1
                for name in menus:
                    if all(sum(bounds[j][name][1] for j in pay)
                           <= beta * (4 * epsilon + sum(bounds[j][name][0] for j in know))
                           for know, pay in zip(seen, spent, strict=True)):
                        assert rms
                        menus[name].append([mask, obs, early])
    return certified, menus, exact_rms


def verify_numerics(numeric, old, archive, parent, receiver, spec, counts, totals):
    pos = numeric["gemm_positions"]
    unit = 1 << (302 + numeric["rms_epsilon_power"])
    cases = []
    for (_, n, group, _, _, captures, _), source, frozen in zip(
        cohort_inputs(numeric), archive["cohorts"], old["cohorts"], strict=True,
    ):
        assert group["keys"] == source["keys"] == frozen["keys"]
        assert group["family"] == source["family"] == frozen["family"]
        channels = n["channels_per_band"]
        assert n["active_outputs"] == 4
        biases = [residual_inputs(x, 4, pos, numeric["residual_multiplier"]) for x in captures]
        counts["cohorts"] += 1
        for bits, case, previous in zip(parent["widths"], source["cases"], frozen["cases"], strict=True):
            assert bits == case["bits"] == previous["bits"]
            original = [linear(x, group["family"], channels, 4, numeric["range_lanes"], pos, bits) for x in captures]
            tiles = [residual_branch(row, bias) for row, bias in zip(original, biases, strict=True)]
            measured = reconstruct(tiles, biases, captures, group["family"], channels, bits, numeric, spec, counts)
            assert measured == case["bounds"]
            eps = unit * sum(len(tile["center"]) for tile in tiles)
            terminal, menus, exact = admit(measured, previous["boxes"], tiles, eps, parent, receiver, counts)
            assert terminal == case["terminal"] and menus == case["menus"]
            assert menus["axis"] == previous["menus"]["directional"]
            affected = sum(1 << i for i, (axis, rotated) in enumerate(previous["boxes"])
                           if max(map(abs, rotated[1])) < max(map(abs, axis[1])))
            subset = {mask for mask in exact if mask & affected and mask not in terminal["axis"]}
            out = totals[str(bits)]
            out["exact_blocked_targets"] += len(subset)
            class_energies = class_control(tiles, biases, captures, group["family"], channels, bits, numeric, spec, out)
            beta = Fraction(4 * parent["tolerance_denominator"]**2 - 1, 4 * parent["tolerance_denominator"]**4)
            cap = beta * (eps + sum(reference for reference, _ in class_energies))
            out["column_class_control_target_masks_admitted"] += sum(
                sum(error for i, (_, error) in enumerate(class_energies) if mask & (1 << i)) <= cap
                for mask in subset
            )
            for name in VERIFIED_VARIANTS:
                out[f"{name}_terminal_masks"] += len(terminal[name])
                out[f"{name}_target_masks_admitted"] += len(subset & set(terminal[name]))
            for name in menus:
                out[f"{name}_joint_plans"] += len(menus[name])
                out[f"{name}_target_masks_in_joint_plans"] += len(
                    subset & {action[0] for action in menus[name]})
            cases.append((case, previous))
    return cases


def verify_graphs(result, parent, receiver, spec, choices, counts):
    timing = parent["replay"]
    short = dict(timing, tile_count=12)
    slots = result["slots"]
    costs = {"equal": 0, "coarse_price": receiver["extra_directional_ticks"],
             "fine_price": spec["fine_extra_observer_ticks"]}
    matrices = {}
    for label, amount in costs.items():
        fee = parent["service"]["observation"] + amount
        configured = dict(parent, service=dict(parent["service"], observation=fee))
        grid = {}
        for action, row in zip(choices[label], result["grids"][label], strict=True):
            assert tuple(row["action"]) == action
            program = dual_stream(action, slots, short["tile_count"], configured, receiver)
            check_scan_leases(program, parent["service"]["input_slots"], action[2], fee)
            check_projection_frame(program, slots[0])
            graph, size, link = spectrum(program, short)
            ratio = Fraction(*row["ratio"])
            certify_timing(graph, size, row["cycle"], row["potential"], ratio)
            assert link == row["link"]
            counts["verified_graphs"] += 1
            counts["verified_edges"] += len(graph)
            if row["witnesses"]:
                assert set(row["witnesses"]) == set(timing["calendars"])
                program = dual_stream(action, slots, timing["tile_count"], configured, receiver)
                for cal, witness in row["witnesses"].items():
                    if witness is not None:
                        assert Fraction(witness["period"], witness["patterns"]) >= max(link, ratio)
                        counts["witness_events"] += verify_lending(program, witness, timing, cal)
                        counts["witnesses"] += 1
            grid[action] = row
        matrices[label] = grid
    return matrices


def verify_cases(cases, archived, grids, calendars, totals):
    for (case, past), service in zip(cases, archived["comparison"], strict=True):
        out = totals[str(case["bits"])]
        for cal in calendars:
            intervals = {}
            for label, method, cost in (
                ("axis", "axis", "equal"), ("coarse_joint", "coarse_joint", "equal"),
                ("fine_joint", "fine_joint", "equal"), ("coarse_priced", "coarse_joint", "coarse_price"),
                ("fine_priced", "fine_joint", "fine_price"),
            ):
                menu = [(action, LOGICAL) for action in case["menus"][method]]
                intervals[label] = verify_comparison(service[cal][label], menu, grids[cost], cal, out)
            lower, upper = intervals["axis"]
            previous = past["timing"][archived["slots"][0] - 1][cal]["directional"]
            assert previous["lower"] == service[cal]["axis"]["lower"]
            assert previous["attained"] == service[cal]["axis"]["attained"]
            out["timing_comparisons"] += 1
            for policy in intervals.keys() - {"axis"}:
                cap, witness = intervals[policy]
                out[f"{policy}_strict_win"] += witness is not None and witness < lower
                out[f"{policy}_witness_win"] += witness is not None and upper is not None and witness < upper
                if not policy.endswith("priced"):
                    assert cap <= lower and (upper is None or witness is not None and witness <= upper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec, receiver, parent, numeric, old = load_inputs(raw)
    mark = sha256(raw).hexdigest()
    data = json.loads(gzip.decompress((directory / "numerical.json.gz").read_bytes()))
    assert data["protocol_sha256"] == mark
    totals = {str(width): Counter() for width in parent["widths"]}
    counts = Counter()
    cases = verify_numerics(numeric, old, data, parent, receiver, spec, counts, totals)
    choices = {cost: sorted({tuple(action) for case, _ in cases for action in case["menus"][kind]})
               for cost, kind in (("equal", "fine_joint"), ("coarse_price", "coarse_joint"), ("fine_price", "fine_joint"))}
    for depth in parent["frame_slots"]:
        report = json.loads(gzip.decompress((directory / f"frames-{depth}.json.gz").read_bytes()))
        assert report["slots"] == [depth, receiver["converter_slots"]] and report["protocol_sha256"] == mark
        grids = verify_graphs(report, parent, receiver, spec, choices, counts)
        verify_cases(cases, report, grids, parent["replay"]["calendars"], totals)
    audit = dict(counts=counts, totals=totals)
    (directory / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
