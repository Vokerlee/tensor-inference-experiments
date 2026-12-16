"""Verify lossless width choices, early metadata availability and timed schedules."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path

from audit_conv_budgeted_issues import AXIS, round_independently
from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check
from audit_conv_matched_fusion import source_pixels
from audit_conv_receiver_schedule import verify_bound
from conv_causal_width import cases, compiled, settings


def support_bound(rows):
    return max(abs(sum(min(values) for values in rows)), abs(sum(max(values) for values in rows)))


def columns(codes, a, b):
    return [[sa * sb * lane[4 * y + x] for y, sa in AXIS[a] for x, sb in AXIS[b]]
            for lane in codes]


def independently_observe(codes, width):
    observed, values = {}, {}
    for a, b in product(range(4), (0, 2, 3)):
        terms = columns(codes, a, b)
        actual = [sum(row) for row in terms]
        p = str(4 * a + b)
        values[p] = actual
        # The column loop in the original terms is inner. Vertical partials
        # therefore combine entries with matching column, not matching row.
        merge = [[row[0] + row[2], row[1] + row[3]] for row in terms]
        observed[p] = {
            "whole": support_bound(list(zip(*terms, strict=True))),
            "raw32": max(support_bound(list(zip(*terms[j:j + width], strict=True)))
                         for j in range(0, len(terms), width)),
            "vertical32": max(support_bound(list(zip(*merge[j:j + width], strict=True)))
                              for j in range(0, len(terms), width)),
            "peak": max(map(abs, actual)),
            "bf16_exact": all(map(exact_bf16_integer, actual)),
        }
    return observed, values


def exact_bf16_integer(value):
    if not value:
        return True
    n = abs(value)
    reduced = n // (n & -n)
    return reduced < 256


def verify_capture(record, raw, previous, study, model, totals):
    width = record["channels"]
    rows = source_pixels(raw, width)
    flat = [value for row in rows for value in row]
    exponent, delta = round_independently(flat, model["common_source_bits"])
    unit = model["unit_exponent"]
    step = 1 << (exponent - unit)
    codes = [(a + e) // step for a, e in zip(flat, delta, strict=True)]
    assert step == record["step"] == previous["step"]
    observed, values = independently_observe([codes[j:j + 16] for j in range(0, len(codes), 16)], study["block_lanes"])
    for prepared in values.values():
        assert all(-126 <= exponent + abs(v).bit_length() - 1 <= 127 for v in prepared if v)
    assert record["planes"] == observed and record["key"] == previous["key"]
    assert record["family"] == previous["family"]
    assert record["common_source_passes"] == (previous["error"] * model["tolerance_denominator"] <= previous["amplitude"])
    totals[f"{width}/cohorts"] += 1
    totals[f"{width}/planes"] += len(observed)
    totals[f"{width}/common_source_passes"] += record["common_source_passes"]
    for plane, bounds in observed.items():
        assert bounds["peak"] == previous["peak"][plane]
        assert bounds["bf16_exact"] == previous["bf16_exact"][plane]
        for kind in ("whole", "raw32", "vertical32", "peak"):
            assert bounds[kind] >= bounds["peak"]
            totals[f"{width}/{kind}_admits"] += bounds[kind] <= study["int8_limit"]


def verify_decisions(p, masks, record, group, spec, study, costs):
    setup = record["setup"]
    channel_count = setup["channels"]
    direct = setup["mode"] == "direct"
    expected_masks = []
    for row in group:
        choices = [] if direct or setup["policy"] == "wide" else sorted(
            int(j) for j, entry in row["planes"].items() if entry[setup["policy"]] <= study["int8_limit"]
        )
        expected_masks.append(choices)
        assert all(row["planes"][str(j)]["peak"] <= study["int8_limit"] for j in choices)
        if not direct:
            assert all(stats["bf16_exact"] for plane, stats in row["planes"].items() if int(plane) not in choices)
    assert expected_masks == masks == record["masks"]
    early, late = costs
    assert [early, late] == record["costs"]
    for tile in range(spec["tile_count"]):
        start, stop = p.tile_boundaries[tile:tile + 2]
        events = p.events[start:stop]
        counts = Counter(e.kind for e in events)
        planned = masks[tile % len(masks)]
        expected = 2 * ((12 * channel_count + 255) // 256) if direct else 24 - len(planned)
        assert counts["matrix"] == expected and counts["F"] == expected
        assert counts["R"] == (24 if setup["mode"] == "external" else 4)
        assert counts["cast_commit"] == len(planned)
        assert counts["observe_source"] == int(early > 0) and counts["observe"] == int(late > 0)
        if early:
            read_id, = [i for i in range(start, stop) if p.events[i].kind == "read"]
            transform_id, = [i for i in range(start, stop) if p.events[i].kind == "transform"]
            stat_id, = [i for i in range(start, stop) if p.events[i].kind == "observe_source"]
            gate_id, = [i for i in range(start, stop) if p.events[i].kind == "format_ready"]
            assert (read_id, 0) in p.events[stat_id].parents and (stat_id, 0) not in p.events[transform_id].parents
            assert set(p.events[gate_id].parents) == {(stat_id, 0), (transform_id, 0)}
            assert all((gate_id, 0) in e.parents for e in events if e.kind in ("reserve", "cast_launch"))
        if late:
            transform_id, = [i for i in range(start, stop) if p.events[i].kind == "transform"]
            stat_id, = [i for i in range(start, stop) if p.events[i].kind == "observe"]
            assert (transform_id, 0) in p.events[stat_id].parents
            assert all((stat_id, 0) in e.parents for e in events if e.kind in ("reserve", "cast_launch"))


def audit_timing(record, group, spec, link, study):
    p, masks, costs = compiled(record["setup"], group, spec, link, study)
    verify_decisions(p, masks, record, group, spec, study, costs)
    lower, edges = verify_bound(p, record["cycle"], spec)
    found = 0
    for calendar, item in record["schedules"].items():
        assert Fraction(*item["lower"]) == lower
        timeline, _, _ = replay(p, calendar, spec["token_ticks"], True)
        assert timeline[p.faces[-1][-1]] == item["final"]
        check_storage(p, timeline, study["result_bytes"], link["raw_slots"])
        if item["witness"] is not None:
            cert = item["witness"]
            check(p, cert, spec, calendar)
            assert lower <= Fraction(*item["upper"]) == Fraction(cert["period"], cert["patterns"])
            found += 1
        else:
            assert item["upper"] is None
    return edges, found


def witness():
    # The four signed input contributions of transform plane (1, 2)
    # can each be large on a different channel or on the same channel.
    positions = [4 * y + x for y, _ in AXIS[1] for x, _ in AXIS[2]]
    signs = [a * b for _, a in AXIS[1] for _, b in AXIS[2]]
    separate = [[0] * 16 for _ in range(4)]
    for c, (p, sign) in enumerate(zip(positions, signs, strict=True)):
        separate[c][p] = 127 * sign
    overflow = [[0] * 16 for _ in range(4)]
    for j, (p, sign) in enumerate(zip(positions, signs, strict=True)):
        overflow[0][p] = (126 if j == 3 else 127) * sign
    apart, _ = independently_observe(separate, 32)
    together, values = independently_observe(overflow, 32)
    assert apart["6"]["peak"] == 127 and apart["6"]["whole"] == 508
    assert together["6"]["peak"] == 507 and not exact_bf16_integer(values["6"][0])
    return dict(separate_peak=127, independent_range_bound=508, simultaneous_peak=507,
                simultaneous_peak_bf16_exact=False)


def classify(a, b):
    if a["upper"] is not None and Fraction(*a["upper"]) < Fraction(*b["lower"]):
        return "faster"
    if b["upper"] is not None and Fraction(*b["upper"]) < Fraction(*a["lower"]):
        return "slower"
    if a["upper"] == a["lower"] == b["upper"] == b["lower"]:
        return "equal"
    return "unresolved"


def comparison(timed):
    grouped = defaultdict(dict)
    for result in timed:
        setup = result["setup"]
        for calendar, rec in result["schedules"].items():
            key = tuple(setup["cohort"]), setup["channels"], setup["rate_id"], calendar
            grouped[key][setup["mode"], setup["policy"]] = rec
    totals = Counter()
    for (_, channels, _, _), peers in grouped.items():
        for (mode, policy), candidate in peers.items():
            if mode != "direct":
                vs_direct = classify(candidate, peers["direct", "encoded"])
                totals[f"{channels}/{mode}/{policy}/vs_direct/{vs_direct}"] += 1
            if policy not in ("wide", "encoded"):
                vs_wide = classify(candidate, peers[mode, "wide"])
                totals[f"{channels}/{mode}/{policy}/vs_wide/{vs_wide}"] += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    saved = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    study, model, spec, link, rates, raw, values = cases()
    data = iter(saved["captures"])
    totals = Counter()
    groups = {}
    for (cohort, replay_rows, _), channels in product(raw, model["channels"]):
        current = []
        for tile, prior in replay_rows:
            capture = next(data)
            assert capture["channels"] == channels
            verify_capture(capture, tile, values[tuple(prior["key"]), prior["family"], channels], study, model, totals)
            current.append(capture)
        groups[cohort, channels] = current
    assert next(data, None) is None
    edges = schedules = 0
    for (setup, group), record in zip(settings(study, rates, groups), saved["timed"], strict=True):
        assert json.loads(json.dumps(setup)) == record["setup"]
        checked, found = audit_timing(record, group, spec, link, study)
        edges += checked
        schedules += found
    report = dict(counts=totals, edges=edges, schedules=schedules, comparisons=comparison(saved["timed"]),
                  interval_controls=witness(),
                  periods=[dict(setup=r["setup"], masks=r["masks"], costs=r["costs"],
                                intervals={key: [rec["lower"], rec["upper"]] for key, rec in r["schedules"].items()})
                           for r in saved["timed"]])
    (arg.directory / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"edges": edges, "schedules": schedules}), flush=True)


if __name__ == "__main__":
    main()
