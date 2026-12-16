"""Verify periodic timing and receiver errors from independent reconstruction."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_credit_deletion import certify as certify_timing
from audit_conv_lend_period_witness import check as verify_lending, periodic_input
from audit_streamed_rms_receiver import linear, residual_branch, residual_inputs
from conv_shared_join import cohort_inputs
from gemm_rms_periodic import PROTOCOL, ROOT
from gemm_rms_periodic_program import compile_stream, hardware_settings


def spectrum(program, timing):
    nodes = periodic_input(program, timing["tile_count"], 1)
    ticks = timing["token_ticks"]
    lengths = [ticks if kind in ("F", "R") else duration for kind, duration, _ in nodes]
    return {(src, dst, lengths[src] + lag, copies): kind
            for dst, (kind, _, sources) in enumerate(nodes)
            for src, copies, lag in sources}, len(nodes), sum(
                cost for cost, (kind, _, _) in zip(lengths, nodes, strict=True) if kind in ("F", "R")
            )


def can_reuse_one_frame(smaller_program, witness, timing):
    starts = witness["starts"]
    length = witness["patterns"]
    window = periodic_input(smaller_program, witness["end_tile"], length)
    assert len(window) == len(starts)
    ticks = timing["token_ticks"]
    finishes = [start + (ticks if kind in ("F", "R") else elapsed)
                for start, (kind, elapsed, _) in zip(starts, window, strict=True)]
    return all(finishes[src] + lag - copies * witness["period"] <= starts[dst]
               for dst, (_, _, incoming) in enumerate(window) for src, copies, lag in incoming)


def hardware_audit(spec, hardware, counts):
    timing = spec["replay"]
    original = {}
    summary = []
    for settings, case in zip(hardware_settings(spec), hardware, strict=True):
        assert list(settings) == case["setting"]
        ports, cast_slots, slots = settings
        copied = []
        for mask, item in zip(range(16), case["rows"], strict=True):
            assert mask == item["mask"]
            program = compile_stream(mask, settings, timing["tile_count"], spec)
            graph, size, link = spectrum(program, timing)
            ratio = Fraction(*item["ratio"])
            certify_timing(graph, size, item["cycle"], item["potential"], ratio)
            assert link == item["link"]
            counts["hardware_graphs"] += 1
            counts["checked_arcs"] += len(graph)
            key = ports, cast_slots, mask
            if slots == 1:
                original[key] = (program, graph)
            else:
                small, earlier = original.pop(key)
                shifted = {(u, v, weight, delay + (kind == "frame")): kind
                           for (u, v, weight, delay), kind in earlier.items()}
                assert shifted == graph
                counts["frame_shifts"] += 1
            actual = {}
            for calendar, witness in item["witness"].items():
                if witness is None:
                    actual[calendar] = None
                    continue
                actual[calendar] = Fraction(witness["period"], witness["patterns"])
                assert actual[calendar] >= max(ratio, link)
                counts["certified_witnesses"] += 1
                counts["checked_periodic_events"] += verify_lending(program, witness, timing, calendar)
                if slots == 2:
                    counts["two_frame_witnesses"] += 1
                    counts["two_frame_timetables_valid_at_one"] += can_reuse_one_frame(small, witness, timing)
            assert set(actual) == set(timing["calendars"])
            copied.append((max(ratio, link), actual))
        summary.append(copied)
    return summary


def exact_after_rms(original, received, epsilon, k):
    # Compare L and R*sqrt(power_orig*power_received), preserving signs.
    r = epsilon + sum(x * x for x in original)
    s = epsilon + sum(x * x for x in received)
    lhs = (2 * k * k - 1) * r * s - (k * k * epsilon) * (r + s)
    rhs = 2 * k * k * sum(x * y for x, y in zip(original, received, strict=True))
    if lhs <= 0 <= rhs:
        return True
    if rhs < 0 <= lhs:
        return False
    if lhs >= 0:
        return lhs * lhs <= rhs * rhs * r * s
    return lhs * lhs >= rhs * rhs * r * s


def masks_for(tiles, epsilon_unit, k):
    assert len(tiles) == 4
    boxes = []
    for tile in tiles:
        reference = 0
        uncertainty = 0
        for (lo, hi), (a, b), center, actual in zip(tile["reference"], tile["bounds"][4], tile["center"],
                                                     tile["actual"][4], strict=True):
            assert lo <= center <= hi and a <= actual <= b
            if lo * hi > 0:
                reference += min(lo * lo, hi * hi)
            uncertainty += max(a * a, b * b)
        boxes.append((reference, uncertainty, len(tile["center"]) * epsilon_unit))
    eps = sum(value[2] for value in boxes)
    original = [z for tile in tiles for z in tile["center"]]
    memberships = {policy: [] for policy in ("local", "pooled", "exact")}
    beta = Fraction(4 * k * k - 1, 4 * k**4)
    for mask in range(16):
        choices = [(mask // (2**i)) % 2 for i in range(len(tiles))]
        local = all(not choice or e <= beta * (r + p) for choice, (r, e, p) in zip(choices, boxes, strict=True))
        demands = [(r, e) for choice, (r, e, _) in zip(choices, boxes, strict=True) if choice]
        pooled = sum(e for _, e in demands) <= beta * (eps + sum(r for r, _ in demands))
        received = [x + e for choice, tile in zip(choices, tiles, strict=True)
                    for x, e in zip(tile["center"], tile["actual"][4 * choice], strict=True)]
        exact = exact_after_rms(original, received, eps, k)
        for policy, valid in (("local", local), ("pooled", pooled), ("exact", exact)):
            if valid:
                memberships[policy].append(mask)
    assert set(memberships["local"]) <= set(memberships["pooled"]) <= set(memberships["exact"])
    return memberships


def verify_intervals(case, table, calendars, counts):
    for settings, row in zip(table, case["periods"], strict=True):
        assert set(row) == set(calendars)
        for calendar in calendars:
            assert row[calendar].keys() == case["masks"].keys()
            for key, masks in case["masks"].items():
                interval = row[calendar][key]
                lower = min(settings[i][0] for i in masks)
                hits = [(settings[i][1][calendar], i) for i in masks if settings[i][1][calendar] is not None]
                assert Fraction(*interval["lower"]) == lower
                if not hits:
                    assert interval["attained"] is None and interval["mask"] is None
                    continue
                value, choice = min(hits)
                assert Fraction(*interval["attained"]) == value and interval["mask"] == choice
                counts[f"{key}_optimal_{case['bits']}"] += lower == value
            label = str(case["bits"])
            local = row[calendar]["local"]
            pooled = row[calendar]["pooled"]
            counts[f"unmatched_witness_{label}"] += local["attained"] is None or pooled["attained"] is None
            if pooled["attained"] is None:
                continue
            pooled_period = Fraction(*pooled["attained"])
            if local["attained"] is not None:
                counts[f"pool_attained_improves_{label}"] += pooled_period < Fraction(*local["attained"])
            counts[f"pool_certified_faster_{label}"] += pooled_period < Fraction(*local["lower"])
            wide = settings[0][1][calendar]
            if wide is not None:
                counts[f"pool_faster_than_wide_{label}"] += pooled_period < wide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    numeric = json.loads((ROOT / spec["numerical_protocol"]).read_bytes())
    report = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    counts = Counter()
    hardware = hardware_audit(spec, report["hardware"], counts)
    numerical_counts = Counter()
    pos = numeric["gemm_positions"]
    for (_, n, cohort, _, _, captures, _), archived in zip(cohort_inputs(numeric), report["cohorts"], strict=True):
        assert (cohort["keys"], cohort["family"]) == (archived["keys"], archived["family"])
        channels, outputs = n["channels_per_band"], n["active_outputs"]
        biases = [residual_inputs(x, outputs, pos, numeric["residual_multiplier"]) for x in captures]
        counts["cohorts"] += 1
        for bits, case in zip(spec["widths"], archived["cases"], strict=True):
            assert bits == case["bits"]
            tiles = [residual_branch(linear(x, cohort["family"], channels, outputs, numeric["range_lanes"], pos, bits), b)
                     for x, b in zip(captures, biases, strict=True)]
            masks = masks_for(tiles, 1 << (302 + numeric["rms_epsilon_power"]), spec["tolerance_denominator"])
            assert masks == case["masks"]
            counts["receiver_masks"] += 16
            for policy, allowed in masks.items():
                numerical_counts[f"{policy}_masks_{bits}"] += len(allowed)
            verify_intervals(case, hardware, spec["replay"]["calendars"], counts)
    assert numerical_counts == report["counts"]
    audit = {"counts": counts, "totals": numerical_counts}
    (directory / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
