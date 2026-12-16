"""Independently verify matched stencils, format headroom, and periods."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path

from audit_conv_budgeted_issues import AXIS, G, filter_value, integer, round_independently
from audit_conv_fused_contrast import independently_round
from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check
from audit_conv_receiver_schedule import verify_bound
from conv_matched_fusion import cases, compiled, settings


def source_pixels(raw, count):
    return [[integer(raw[8 * c + j % 8][j // 8]) << 15 for j in range(16)] for c in range(count)]


def spatial(activation, family, outputs):
    channels = len(activation)
    result = []
    for o in range(outputs):
        y = []
        for i, j in product(range(2), repeat=2):
            window = [(4 * (i + a) + j + b, a, b) for a, b in product(range(3), repeat=2)]
            y.append(sum(activation[c][p] * filter_value(c, o, a, b, family)
                         for c in range(channels) for p, a, b in window))
        result.append(y)
    return result


def spatial_difference(values):
    return [[a - b, c - d] for a, b, c, d in values]


def format_planes(codes, family, outputs):
    live = [i for i in range(16) if i % 4 != 1]
    peak, exact, products = {}, {}, {}
    for p in live:
        y, x = divmod(p, 4)
        transformed = [sum(a * b * row[4 * i + j] for (i, a), (j, b) in product(AXIS[y], AXIS[x]))
                       for row in codes]
        peak[str(p)] = max(map(abs, transformed))
        exact[str(p)] = all(abs(v) == round(Fraction(abs(v), 1 << max(0, abs(v).bit_length() - 8))) *
                            (1 << max(0, abs(v).bit_length() - 8)) for v in transformed)
        products[p] = [sum(transformed[c] * sum(G[y][a] * G[x][b] * filter_value(c, o, a, b, family)
                                               for a, b in product(range(3), repeat=2))
                           for c in range(len(codes))) for o in range(outputs)]
    expected = []
    vertical = ((1, 1, 1, 0), (0, 1, -1, -1))
    horizontal = (1, 0, 2, 1)
    for o in range(outputs):
        expected.append([Fraction(sum(a[p // 4] * horizontal[p % 4] * products[p][o] for p in live), 4)
                         for a in vertical])
    return peak, exact, expected


def verification_value(record, raw, prior, outputs, channels, study, totals):
    assert [record["key"], record["family"], record["channels"]] == [prior["key"], prior["family"], channels]
    source = source_pixels(raw, channels)
    s = spatial(source, prior["family"], outputs)
    original = spatial_difference(s)
    assert record["exact"] == original
    flattened = [x for tile in source for x in tile]
    exponent, delta = round_independently(flattened, study["common_source_bits"])
    unit = study["unit_exponent"]
    step = 1 << (exponent - unit)
    reconstructed = [(a + e) // step for a, e in zip(flattened, delta, strict=True)]
    assert step == record["step"]
    codes = [reconstructed[j:j + 16] for j in range(0, len(reconstructed), 16)]
    narrowed = spatial_difference(spatial(codes, prior["family"], outputs))
    peak, bf16, wino = format_planes(codes, prior["family"], outputs)
    assert narrowed == wino == record["narrow_coefficients"]
    assert peak == record["peak"] and bf16 == record["bf16_exact"]
    amp = max([1 << -unit] + [abs(y) for row in s for y in row])
    error = max(abs(q * step - y) for a, b in zip(narrowed, original, strict=True)
                for q, y in zip(a, b, strict=True))
    assert (amp, error) == (record["amplitude"], record["error"])
    separated = [[independently_round(y, unit) for y in row] for row in s]
    full = [[independently_round(v, unit) for v in row] for row in spatial_difference(separated)]
    fused = [[independently_round(v, unit) for v in row] for row in original]
    assert full == record["full_float"] and fused == record["fused_float"]
    label = str(channels)
    totals[f"{label}/captures"] += 1
    totals[f"{label}/realized_common_source_passes"] += error * study["tolerance_denominator"] <= amp
    totals[f"{label}/fp32_changed"] += sum(a != b for row, other in zip(full, fused, strict=True)
                                          for a, b in zip(row, other, strict=True))
    totals[f"{label}/planes"] += len(peak)
    totals[f"{label}/int8_fits"] += sum(value <= 127 for value in peak.values())
    totals[f"{label}/wide_bf16_exact_fails"] += sum(not pass_ for pass_ in bf16.values())
    totals[f"{label}/conditional_int16_issues"] += sum(1 if v <= 127 else (channels + 127) // 128
                                                      for v in peak.values())
    totals[f"{label}/conditional_direct_int8_issues"] += 2 * ((12 * channels + 255) // 256)


def threshold_control():
    # The left and right windows share one source at equal weight.
    # Both quantization steps are legal for the source magnitude 3/2.
    source = Fraction(3, 2)
    wide = source - source
    same_source = round(source) - round(source)
    separate = round(source) - Fraction(round(2 * source), 2)
    assert wide == same_source == 0 and separate == Fraction(1, 2)
    return dict(exact=str(wide), common_scale=str(same_source), separate_scales=str(separate))


def verify_timing(entry, spec, link):
    setup = entry["setup"]
    p = compiled(setup, spec, link)
    channels = setup["channels"]
    mode = setup["mode"]
    expected = 2 * ((12 * channels + 127) // 128) if mode == "direct" else 12 * ((channels + 127) // 128)
    returns = 24 if mode == "external" else 4
    for i, faces in enumerate(p.faces):
        assert len(faces) == 2
        events = p.events[p.tile_boundaries[i]:p.tile_boundaries[i + 1]]
        counts = Counter(e.kind for e in events)
        assert counts["matrix"] == counts["F"] == expected
        assert counts["R"] == returns
        assert counts["vector"] == (2 if mode == "direct" else 16)
        assert counts["read"] == 1 and counts["transform"] == (mode != "direct")
        assert counts["cast_launch"] == counts["observe"] == 0
    assert len(p.arena_leases) == spec["tile_count"] * (2 if mode == "direct" else 14)
    edges = 0
    lower, count = verify_bound(p, entry["cycle"], spec)
    edges += count
    found = 0
    for calendar, item in entry["schedules"].items():
        assert Fraction(*item["lower"]) == lower
        timeline, _, _ = replay(p, calendar, spec["token_ticks"], True)
        assert timeline[p.faces[-1][-1]] == item["final"]
        check_storage(p, timeline, setup["result_bytes"], link["raw_slots"])
        if item["witness"] is not None:
            certificate = item["witness"]
            check(p, certificate, spec, calendar)
            assert lower <= Fraction(*item["upper"]) == Fraction(certificate["period"], certificate["patterns"])
            found += 1
        else:
            assert item["upper"] is None
    return edges, found


def wins(cases):
    grouped = defaultdict(dict)
    for row in cases:
        key = row["setup"]
        for calendar, time in row["schedules"].items():
            grouped[key["channels"], key["rate_id"], key["result_bytes"], calendar][key["mode"]] = time
    totals = Counter()
    for (channels, rate, capacity, calendar), peers in grouped.items():
        for other in ("external", "local"):
            a, b = peers["direct"], peers[other]
            prefix = f"{channels}/direct-v-{other}"
            if a["upper"] is not None and Fraction(*a["upper"]) < Fraction(*b["lower"]):
                totals[f"{prefix}/direct_faster"] += 1
            elif b["upper"] is not None and Fraction(*b["upper"]) < Fraction(*a["lower"]):
                totals[f"{prefix}/winograd_faster"] += 1
            elif a["upper"] == a["lower"] == b["upper"] == b["lower"]:
                totals[f"{prefix}/equal"] += 1
            else:
                totals[f"{prefix}/unresolved"] += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    saved = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    study, spec, link, rates, raw = cases()
    totals = Counter()
    expected = ((tile, prior, outputs, channels)
                for _, group, outputs in raw for tile, prior in group for channels in study["channels"])
    for args, row in zip(expected, saved["values"], strict=True):
        verification_value(row, *args, study, totals)
    edges = schedules = 0
    for setup, entry in zip(settings(study, rates, link), saved["timing"], strict=True):
        assert json.loads(json.dumps(setup)) == entry["setup"]
        checked, found = verify_timing(entry, spec, link)
        edges += checked
        schedules += found
    report = dict(counts=totals, edges=edges, schedules=schedules, outcomes=wins(saved["timing"]),
                  separate_scale_control=threshold_control(),
                  periods=[dict(setup=c["setup"], intervals={key: [rec["lower"], rec["upper"]]
                                                            for key, rec in c["schedules"].items()})
                           for c in saved["timing"]])
    (arg.directory / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"edges": edges, "schedules": schedules}), flush=True)


if __name__ == "__main__":
    main()
