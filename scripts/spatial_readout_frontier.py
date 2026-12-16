"""Compose a finite convolution format menu with signed downstream readouts."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from banked_compact_observer import while_live
from conv_budgeted_issues import UNIT, blocks, minimum_header, round_group, weights
from conv_finite_format import PRODUCT_UNIT, exact_receive, ordered_sum, rn, rounded_receive
from conv_receiver_energy import dot
from ordered_buffer_flow import Window, raw_lifetimes
from service_duration_frontier import (
    earliest_publication, exact_finish, greedy, output_ready, witness_inputs,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/spatial-readout-frontier-20261217/protocol.json"
WIDE = "wide"
NIBBLES = ("int4", "e2m1")
E2M1_HALF_LEVELS = (0, 1, 2, 3, 4, 6, 8, 12)


def e2m1(values):
    peak = max(map(abs, values))
    if peak == 0:
        return values
    header = minimum_header(peak, UNIT, 6)
    quantum = 1 << max(0, header - UNIT - 1)
    amplitudes = [x * quantum for x in E2M1_HALF_LEVELS]
    assert peak <= amplitudes[-1]
    result = []
    for value in values:
        code = min(range(len(amplitudes)), key=lambda index: (abs(amplitudes[index] - abs(value)), index % 2))
        result.append(amplitudes[code] if value >= 0 else -amplitudes[code])
    return result


def prepared(front, fmt):
    if fmt == WIDE:
        return front
    if fmt == "e2m1":
        return e2m1(front)
    error = round_group(front, {"int8": 8, "int4": 4}[fmt])[1]
    return [value + difference for value, difference in zip(front, error, strict=True)]


def fp32(value):
    return rn(value, 24, -149, PRODUCT_UNIT)


def receive(path, subissues):
    if path == "winograd":
        return rounded_receive(path, [ordered_sum(block, fp32) for block in subissues])
    return [ordered_sum([term for block in subissues[i:i + 9] for term in block], fp32)
            for i in range(0, len(subissues), 9)]


def tile_values(path, tile, mask, filters, outputs, formats):
    reference = [[] for _ in range(outputs)]
    partial = {mode: [[] for _ in range(outputs)] for mode in formats}
    packets = list(blocks(tile, filters, outputs, path))
    assert len(mask) == len(packets)
    for (row, kernel, _), narrow in zip(packets, mask, strict=True):
        front = [rn(value, 8, -133, UNIT) for value in row]
        for lane, w in enumerate(kernel):
            reference[lane].append(dot(row, w))
        for mode in formats:
            fmt = mode if narrow else WIDE
            data = prepared(front, fmt)
            width = 128 if fmt == WIDE else 256
            for lane, w in enumerate(kernel):
                partial[mode][lane].append([dot(data[p:p + width], w[p:p + width])
                                            for p in range(0, len(data), width)])
    return (
        tuple(value for lane in reference for value in exact_receive(path, lane)),
        {mode: tuple(value for lane in terms for value in receive(path, lane))
         for mode, terms in partial.items()},
    )


def vector_stage(tiles, bias):
    return tuple(tuple(max(value - bias, 0) for value in tile) for tile in tiles)


def matrix_stage(tiles, sign):
    return tuple(a + sign * b for a, b in zip(*tiles, strict=True))


def difference(reference, candidate):
    assert len(reference) == len(candidate)
    return dict(error=max(abs(a - b) for a, b in zip(reference, candidate, strict=True)),
                amplitude=max(1 << -PRODUCT_UNIT, max(map(abs, reference))))


def outputs_at_cuts(reference, candidate, bias):
    observed = {}
    observed["spatial"] = difference(reference[0] + reference[1], candidate[0] + candidate[1])
    a, b = vector_stage(reference, bias), vector_stage(candidate, bias)
    observed["relu"] = difference(a[0] + a[1], b[0] + b[1])
    for name, sign in (("sum", 1), ("difference", -1)):
        observed[name] = difference(matrix_stage(a, sign), matrix_stage(b, sign))
    return observed


def selected_formats(mask, modes):
    per_tile = len(mask) // len(modes)
    return [modes[i // per_tile] if narrow else WIDE for i, narrow in enumerate(mask)]


def releases(ready, issued, packets, service, nibble):
    cursor = 0
    ready_publication = []
    for when, (observed, _, _), fmt in zip(ready, issued, packets, strict=True):
        if fmt != WIDE:
            cursor = max(cursor, observed) + service + (nibble if fmt in NIBBLES else 0)
            when = max(when, cursor)
        ready_publication.append(when)
    return ready_publication


def timings(case, profile, mask, menus, spec, upstream, bank, path, charge):
    profile = dict(profile, cache_reads={tuple(w): tick for w, tick in case["reads"]})
    words, users, latency = raw_lifetimes(profile, path, bank)
    ready = profile["ready"]
    origin, period = ready[0], case["setting"][-1]
    per_tile = profile["per_tile"]
    assert len(ready) == len(mask) == 2 * per_tile
    returns, epilogue = (32, 16) if path == "winograd" else (8, 4)
    nibble = spec["four_bit_extra_ticks"]
    issued = case["compact"]["issued"]
    worst = selected_formats(mask, ("int4", "int4"))
    bound = earliest_publication(releases(ready, issued, worst, charge, nibble), period, origin)
    latest = [tick + upstream["preparation_slack_packets"] * period for tick in bound]
    timings = {}
    for modes in menus:
        canonical = tuple("int4" if fmt == "e2m1" else fmt for fmt in modes)
        if canonical in timings:
            timings[modes] = timings[canonical]
            continue
        packets = selected_formats(mask, modes)
        visible = releases(ready, issued, packets, charge, nibble)
        birth = [Window(first, last) for first, last in zip(visible, latest, strict=True)]
        duration = [2 if fmt == WIDE else 1 for fmt in packets]
        sizes = [512 if fmt == WIDE else 128 if fmt in NIBBLES else 256 for fmt in packets]
        reserve = bank["metadata_slots"] * bank["metadata_bytes"] if any(fmt != WIDE for fmt in packets) else 0
        _, earliest = greedy(birth, duration, period, origin)
        milestones = [earliest[i] + duration[i] for i in range(per_tile - 1, len(duration), per_tile)]
        horizon = output_ready(milestones, returns, epilogue) + upstream["finish_slack_ticks"]
        result = exact_finish(birth, duration, sizes, words, users, latency, period, origin, returns, epilogue,
                              per_tile, reserve, spec["shared_capacity"], horizon, {})
        if result is not None:
            result = dict(result, graph_finish=result["finish"] + spec["readout_ticks"], bytes_sent=sum(sizes),
                          issues=sum(duration), metadata_bytes=bank["metadata_bytes"] * sum(fmt != WIDE for fmt in packets))
        timings[modes] = result
    assert timings[(WIDE, WIDE)] is not None
    return timings


def admissible(metric, tolerance):
    return metric["error"] * tolerance <= metric["amplitude"]


def winners(timing, metrics, tolerance):
    deadline = timing[(WIDE, WIDE)]["graph_finish"]
    choices = [(modes, times) for modes, times in timing.items()
               if times is not None and times["graph_finish"] <= deadline]
    terminal = {}
    for cut in ("spatial", "relu", "sum", "difference"):
        bound = [row for row in choices if admissible(metrics[row[0]][cut], tolerance)]
        # Keep all objective ties so that a tie-break cannot hide a disjoint decision.
        def score(row):
            return row[1]["bytes_sent"], row[1]["graph_finish"]
        optimum = min(map(score, bound), default=None)
        terminal[cut] = [list(row[0]) for row in bound if score(row) == optimum]
    return terminal


def independent_controls():
    assert e2m1([12, -12, 3, 5]) == [12, -12, 3, 4]
    assert prepared([0] * 4, "int4") == [0] * 4
    reference = ((8,), (8,))
    same_sign = outputs_at_cuts(reference, ((9,), (9,)), 0)
    opposed = outputs_at_cuts(reference, ((9,), (7,)), 0)
    assert same_sign["spatial"] == opposed["spatial"] and same_sign["relu"] == opposed["relu"]
    assert (same_sign["sum"]["error"], same_sign["difference"]["error"]) == (2, 0)
    assert (opposed["sum"]["error"], opposed["difference"]["error"]) == (0, 2)
    assert vector_stage(((-1, 0, 1), (-2, 2, 3)), 1) == ((0, 0, 0), (0, 1, 2))


def replay(spec):
    upstream = json.loads((ROOT / spec["upstream_protocol"]).read_text())
    bank = json.loads((ROOT / spec["banked_protocol"]).read_text())
    inputs, lowerings = {}, {}
    for name, key, case, mask, tiles, outputs, _ in witness_inputs(upstream, bank):
        label = case["label"][0]
        inputs[label] = (tiles, outputs)
        if name.endswith("/coallocated"):
            lowerings[key[0]] = (key[1], case, mask)
    assert lowerings.keys() == {"im2col", "winograd"}
    assert set(spec["captures"]) == inputs.keys()
    formats = spec["formats"]
    menus = tuple(product(formats, repeat=2))
    results = {}
    calendar = {}
    for path, (setting, case, mask) in lowerings.items():
        profile = while_live(bank, setting, path)
        assert profile is not None
        timing = {charge: timings(case, profile, mask, menus, spec, upstream, bank, path, charge)
                  for charge in spec["descriptor_ticks"]}
        per_tile = profile["per_tile"]
        assert all(timing[charge][("int4", "int4")] == timing[charge][("e2m1", "e2m1")]
                   for charge in timing)
        calendar[path] = {str(charge): {"+".join(modes): times for modes, times in table.items()}
                          for charge, table in timing.items()}
        results[path] = []
        for label, family in product(spec["captures"], spec["families"]):
            tiles, outputs = inputs[label]
            filters = weights(len(tiles[0]) // 8, outputs, family)
            parts = [tile_values(path, tile, mask[i * per_tile:(i + 1) * per_tile], filters, outputs, formats)
                     for i, tile in enumerate(tiles)]
            reference = (parts[0][0], parts[1][0])
            bias = max(abs(value) for tile in reference for value in tile) // 2
            metrics = {modes: outputs_at_cuts(reference, (parts[0][1][modes[0]], parts[1][1][modes[1]]), bias)
                       for modes in menus}
            rows = {str(charge): {str(k): winners(table, metrics, k) for k in spec["tolerance_denominators"]}
                    for charge, table in timing.items()}
            results[path].append(dict(capture=label, family=family, reference=reference, bias=bias,
                                      metrics={"+".join(modes): values for modes, values in metrics.items()},
                                      choices=rows))
        print(path, {charge: sum(result is not None for result in table.values()) for charge, table in timing.items()}, flush=True)
    for im2col, winograd in zip(results["im2col"], results["winograd"], strict=True):
        assert (im2col["capture"], im2col["family"], im2col["reference"]) == (
            winograd["capture"], winograd["family"], winograd["reference"])
    return results, calendar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    independent_controls()
    cases, calendar = replay(json.loads(protocol))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=cases, calendar=calendar)
    (args.output / "cases.json.gz").write_bytes(gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
