"""Verify inverse liveness, finite-rounding witnesses and scheduled leases."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path

from audit_conv_budgeted_issues import block_inputs, round_independently
from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check
from audit_conv_receiver_schedule import verify_bound, verify_receiver_storage
from conv_fused_contrast import compile_variant, inputs


def exact_inverse(planes):
    a0, a1 = (1, 1, 1, 0), (0, 1, -1, -1)
    return [sum(cy[i] * cx[j] * planes[4 * i + j] for i, j in product(range(4), repeat=2))
            for cy, cx in product((a0, a1), repeat=2)]


def liveness_basis(declared):
    actual = {name: [] for name in declared}
    for j in range(16):
        basis = [int(i == j) for i in range(16)]
        a, b, c, d = exact_inverse(basis)
        receivers = dict(horizontal=(a-b, c-d), vertical=(a-c, b-d), single=(a,),
                         horizontal_plus_first=(a-b, c-d, a), horizontal_plus_fanout=(a-b, c-d, a, c))
        for name, result in receivers.items():
            if any(result):
                actual[name].append(j)
    assert declared == actual
    assert actual["horizontal"] == [j for j in range(16) if j % 4 != 1]
    assert len(actual["vertical"]) == 12 and len(actual["single"]) == 9
    assert len(actual["horizontal_plus_first"]) == 15 and len(actual["horizontal_plus_fanout"]) == 16
    return {key: len(rows) for key, rows in actual.items()}


def independently_round(value, unit):
    # Work in real-value rationals to select a nearest-even grid point.
    if value == 0:
        return 0
    exponent = abs(value).bit_length() - 1 + unit
    quantum = 2 ** max(0, exponent - 23 - unit, -149 - unit)
    code = round(Fraction(value, quantum))
    result = code * quantum
    assert abs(result) < 1 << (128 - unit)
    return result


def scalar_add(a, b, unit):
    rounded = independently_round(a[0] + b[0], unit)
    return rounded, a[1] + b[1] + abs(rounded - (a[0] + b[0]))


def negative(pair):
    return -pair[0], pair[1]


def sum3(a, b, c, unit):
    return scalar_add(scalar_add(a, b, unit), c, unit)


def replay_vector(native, unit, fused):
    rounded = [(independently_round(x, unit), abs(x - independently_round(x, unit))) for x in native]
    if fused:
        horizontal = []
        for j in range(0, 16, 4):
            q0, _, q2, q3 = rounded[j:j + 4]
            horizontal.append(sum3(q0, scalar_add(q2, q2, unit), q3, unit))
        a, b, c, d = horizontal
        return [sum3(a, b, c, unit), sum3(b, negative(c), negative(d), unit)]
    upper, lower = [], []
    for j in range(4):
        a, b, c, d = [rounded[j + 4 * offset] for offset in range(4)]
        upper.append(sum3(a, b, c, unit))
        lower.append(sum3(b, negative(c), negative(d), unit))
    result = []
    for a, b, c, d in (upper, lower):
        first = sum3(a, b, c, unit)
        last = sum3(b, negative(c), negative(d), unit)
        result.append(scalar_add(first, negative(last), unit))
    return result


def plane_values(raw, prior, outputs, mask):
    result = []
    for i, (row, kernel, _) in enumerate(block_inputs(raw, outputs, prior["family"], "winograd")):
        if i in mask:
            _, delta = round_independently(row, prior["bits"])
            row = [a + b for a, b in zip(row, delta, strict=True)]
        result.append([2 * sum(a * b for a, b in zip(row, w, strict=True)) for w in kernel])
    return list(zip(*result, strict=True))


def verify_numerical(record, raw, prior, outputs, mask, unit, statistics, maxima):
    assert record["key"] == prior["key"] and record["amplitude"] == prior["amplitude"]
    for phase, selection in (("wide", []), ("narrow", mask)):
        planes = plane_values(raw, prior, outputs, selection)
        for column, saved in zip(planes, record["channels"][phase], strict=True):
            spatial = exact_inverse(column)
            ideal = [spatial[0] - spatial[1], spatial[2] - spatial[3]]
            changed = exact_inverse([x if j % 4 != 1 else 0 for j, x in enumerate(column)])
            assert ideal == [changed[0] - changed[1], changed[2] - changed[3]] == saved["exact"]
            full, fused = (replay_vector(column, unit, option) for option in (False, True))
            assert list(map(list, full)) == saved["full"] and list(map(list, fused)) == saved["fused"]
            for exact, (a, r_a), (b, r_b) in zip(ideal, full, fused, strict=True):
                assert abs(a - exact) <= r_a and abs(b - exact) <= r_b and abs(a - b) <= r_a + r_b
                statistics[f"{phase}/lanes"] += 1
                statistics[f"{phase}/changed_fp32"] += a != b
                maxima[f"{phase}/measured"] = max(maxima.get(f"{phase}/measured", 0),
                                                  Fraction(abs(a - b), prior["amplitude"]))
                maxima[f"{phase}/envelope"] = max(maxima.get(f"{phase}/envelope", 0),
                                                  Fraction(r_a + r_b, prior["amplitude"]))


def negative_controls(unit):
    finite = [0] * 16
    scale = 1 << -unit
    finite[0], finite[1], finite[3] = 2**24 * scale, scale, -(2**24 + 2) * scale
    orig = replay_vector(finite, unit, False)[0][0]
    fused = replay_vector(finite, unit, True)[0][0]
    assert (orig, fused) == (-4 * scale, -2 * scale)
    native = [-1, 1, 0, -1] + [0] * 12
    before, after = exact_inverse(native), exact_inverse([-1, 0, 0, -1] + [0] * 12)
    assert before[0] - before[1] == after[0] - after[1] == -2
    before_relu = max(0, before[0]) - max(0, before[1])
    after_relu = max(0, after[0]) - max(0, after[1])
    assert (before_relu, after_relu) == (-2, -1)
    return dict(binary32_after_spatial_adds=[orig // scale, fused // scale],
                relu_before_contrast=[before_relu, after_relu])


def verify_actions(program, masks, record, spec):
    variant = record["variant"]
    mode = record["setup"]["mode"]
    pruning = variant.startswith("fused_prune_")
    fused = variant.startswith("fused")
    narrow = variant not in ("full_wide", "fused_prune_wide")
    live = 12 if pruning else 16
    assert record["masks"] == masks
    for i in range(spec["tile_count"]):
        events = program.events[program.tile_boundaries[i]:program.tile_boundaries[i + 1]]
        counts = Counter(event.kind for event in events)
        planned = masks[i % len(masks)]
        assert counts["matrix"] == counts["F"] == 2 * live - len(planned)
        assert counts["cast_commit"] == counts["cast_launch"] == len(planned)
        assert counts["vector"] == (16 if fused else 28)
        assert counts["consumer"] == (0 if fused else 2) and len(program.faces[i]) == 2
        expected_returns = 2 * live if mode == "external" else (4 if fused else 8)
        assert counts["R"] == expected_returns
        assert counts["observe"] == narrow
        assert counts["observe"] == int(any(e.kind == "observe" for e in events))
    reservation = (live + 2) if fused else 20
    assert len(program.arena_leases) == reservation * spec["tile_count"]


def verify_timed(record, selected, group, spec, link):
    setup = record["setup"]
    program, receiver, masks = compile_variant(setup, selected, group, spec, link, record["variant"])
    verify_actions(program, masks, record, spec)
    lower, edges = verify_bound(program, record["cycle"], spec)
    certificates = 0
    for calendar, item in record["schedules"].items():
        assert Fraction(*item["lower"]) == lower
        timeline, _, _ = replay(program, calendar, spec["token_ticks"], True)
        assert timeline[program.faces[-1][-1]] == item["final"]
        check_storage(program, timeline, setup["result_bytes"], link["raw_slots"])
        if receiver:
            verify_receiver_storage(program, timeline, receiver, spec["downstream_reservations"])
        witness = item["witness"]
        if witness is not None:
            check(program, witness, spec, calendar)
            assert lower <= Fraction(*item["upper"]) == Fraction(witness["period"], witness["patterns"])
            certificates += 1
        else:
            assert item["upper"] is None
    return edges, certificates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    saved = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    ranks = liveness_basis(saved["planes"])
    numeric = iter(saved["numeric"])
    timed = iter(saved["timed"])
    stats, maxima = Counter(), {}
    edges = schedules = 0
    for cohort, selected, raw, group, outputs, spec, link, rate, study in inputs():
        for (pairs, prior), mask in zip(raw, selected, strict=True):
            verify_numerical(next(numeric), pairs, prior, outputs, mask, study["unit_exponent"], stats, maxima)
        for mode, capacity, variant in product(("external", "local"), link["result_bytes"], study["variants"]):
            case = next(timed)
            assert case["setup"] == dict(cohort=list(cohort), rate=list(rate), result_bytes=capacity,
                                         receiver="contrast", mode=mode, policy="charged")
            assert case["variant"] == variant
            checked, found = verify_timed(case, selected, group, spec, link)
            edges += checked
            schedules += found
    assert next(numeric, None) is None and next(timed, None) is None
    controls = negative_controls(study["unit_exponent"])
    rows = []
    for case in saved["timed"]:
        rows.append(dict(setup=case["setup"], variant=case["variant"],
                         intervals={key: [rec["lower"], rec["upper"]] for key, rec in case["schedules"].items()}))
    report = dict(planes=ranks, counts=stats, max_relative={k: float(v) for k, v in maxima.items()},
                  negative_controls=controls, checked_edges=edges, schedules=schedules, settings=rows)
    (arg.directory / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"checked_edges": edges, "schedules": schedules, "numeric_lanes": stats}), flush=True)


if __name__ == "__main__":
    main()
