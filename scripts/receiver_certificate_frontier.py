"""Price pre-issue signed error certificates at a common convolution/readout cut."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from banked_compact_observer import while_live
from conv_budgeted_issues import AT, UNIT, blocks, weights
from conv_finite_format import PRODUCT_UNIT, rn
from ordered_buffer_flow import Window, raw_lifetimes
from service_duration_frontier import (
    earliest_publication, exact, exact_finish, internal_deadlines, issue_immediately, last_finish, output_ready, witness_inputs,
)
from spatial_readout_frontier import NIBBLES, WIDE, prepared, selected_formats, tile_values


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/receiver-certificate-frontier-20261217/protocol.json"
UNIT_VALUE = 1 << -PRODUCT_UNIT


@dataclass(frozen=True)
class Interval:
    lo: int = 0
    hi: int = 0

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def signed(self, sign):
        return self if sign > 0 else Interval(-self.hi, -self.lo)

    def inflated(self, radius):
        return Interval(self.lo - radius, self.hi + radius)

    def magnitude(self):
        return max(abs(self.lo), abs(self.hi))

    def lower_magnitude(self):
        return max(0, self.lo, -self.hi)

    def contains(self, value):
        return self.lo <= value <= self.hi


def envelope(values, low, high):
    total, absolute = values
    center = (low + high) * total
    radius = (high - low) * absolute
    return Interval((center - radius) // 2, -(-(center + radius) // 2))


def moments(values):
    return sum(values), sum(map(abs, values))


def round_radius(magnitude):
    # A finite FP32 result lies within half a bin of its argument on this lattice.
    return 1 << max(0, magnitude.bit_length() - 25)


def sum_radius(magnitudes):
    absolute, allowance = 0, 0
    for term in magnitudes:
        absolute += term
        allowance += round_radius(absolute + allowance)
    return allowance


def scatter(destination, terms, gain):
    for bound, coefficient in zip(terms, gain, strict=True):
        if coefficient:
            destination = destination + bound.signed(coefficient)
    return destination


def receive_winograd(source, error, highs):
    """Bound the rounded Winograd accumulation, then its two inverse axes."""
    final = []
    internal = [sum_radius(terms) for terms in highs]
    computed = [sum(terms) + r for terms, r in zip(highs, internal, strict=True)]
    for ay, ax in product(AT, repeat=2):
        gain = [a * b for a, b in product(ay, ax)]
        stage = [sum(computed[i * 4 + j] for i in range(4) if ay[i]) for j in range(4) if ax[j]]
        radius = sum(r for r, m in zip(internal, gain, strict=True) if m)
        mid = sum(round_radius(x) for x in stage)
        radius += mid + round_radius(sum(stage) + mid)
        final.append((scatter(Interval(), source, gain), scatter(Interval(), error, gain).inflated(radius)))
    return final


def receive_im2col(source, error, highs):
    group = len(source) // 4
    return [(sum(source[i:i + group], Interval()),
             sum(error[i:i + group], Interval()).inflated(
                 sum_radius(term for packet in highs[i:i + group] for term in packet)))
            for i in range(0, len(source), group)]


def tile_certificate(path, raw, selected, filters, outputs, mode, size):
    packets = list(blocks(raw, filters, outputs, path))
    assert len(packets) == len(selected)
    reference = [[] for _ in range(outputs)]
    error = [[] for _ in range(outputs)]
    magnitudes = [[] for _ in range(outputs)]
    for (row, kernel, _), narrow in zip(packets, selected, strict=True):
        fmt = mode if narrow else WIDE
        width = 128 if fmt == WIDE else 256
        activation = [rn(value, 8, -133, UNIT) for value in row]
        rounded = prepared(activation, fmt)
        residual = [q - x for x, q in zip(row, rounded, strict=True)]
        xstats = [moments(row[i:i + size]) for i in range(0, len(row), size)]
        estats = [moments(residual[i:i + size]) for i in range(0, len(row), size)]
        for lane, w in enumerate(kernel):
            bounds = []
            for i in range(0, len(w), size):
                weights_group = w[i:i + size]
                bounds.append((min(weights_group), max(weights_group)))
            source = [envelope(stats, *bound) for stats, bound in zip(xstats, bounds, strict=True)]
            delta = [envelope(stats, *bound) for stats, bound in zip(estats, bounds, strict=True)]
            reference[lane].append(sum(source, Interval()))
            error[lane].append(sum(delta, Interval()))
            # Bound a native issue separately when the observer spans both BF16 issues.
            upper = []
            for i in range(0, len(w), width):
                if size > width:
                    upper.append(max(map(abs, bounds[0])) * (xstats[0][1] + estats[0][1]))
                else:
                    begin = i // size
                    stop = (i + width) // size
                    upper.append(sum((source[j] + delta[j]).magnitude() for j in range(begin, stop)))
            magnitudes[lane].append(upper)
    receiver = receive_winograd if path == "winograd" else receive_im2col
    return tuple(bound for lane in zip(reference, error, magnitudes, strict=True) for bound in receiver(*lane))


def relu(value):
    return max(0, value)


def nonlinear(source, error, bias):
    shifted = Interval(source.lo - bias, source.hi - bias)
    corners = [relu(a + b) - relu(a) for a, b in product((shifted.lo, shifted.hi), (error.lo, error.hi))]
    return Interval(relu(shifted.lo), relu(shifted.hi)), Interval(min(corners), max(corners))


def suffix(tile_a, tile_b, bias, readout):
    sign = 1 if readout == "sum" else -1
    signed, unsigned, reference = [], [], []
    for (xa, ea), (xb, eb) in zip(tile_a, tile_b, strict=True):
        va, da = nonlinear(xa, ea, bias)
        vb, db = nonlinear(xb, eb, bias)
        reference.append((va + vb.signed(sign)).lower_magnitude())
        signed.append((da + db.signed(sign)).magnitude())
        unsigned.append(da.magnitude() + db.magnitude())
    return dict(bound=max(signed), neutral=max(unsigned), amplitude=max(UNIT_VALUE, max(reference)))


def publication_deadlines(horizon, duration, per_tile, returns, epilogue, origin, period):
    completion = internal_deadlines(horizon, len(duration) // per_tile, returns, epilogue)
    starts = [finish - ticks for finish, ticks in zip(last_finish(completion, per_tile), duration, strict=True)]
    for i in reversed(range(len(starts) - 1)):
        starts[i] = min(starts[i], starts[i + 1] - duration[i])
    latest = [origin + (tick - origin) // period * period for tick in starts]
    for i in reversed(range(len(latest) - 1)):
        latest[i] = min(latest[i], latest[i + 1] - period)
    return latest


def latest_common_gate(ready, issued, descriptor, packets, latest):
    """Last feasible shared observation time in the unbounded-storage model."""
    if any(first > last for first, last in zip(ready, latest, strict=True)):
        return None
    queued, cumulative = 0, 0
    limits = []
    for (seen, _, _), cost, fmt, limit in zip(issued, descriptor, packets, latest, strict=True):
        if fmt == WIDE:
            continue
        cumulative += cost
        queued = max(queued, seen) + cost
        if queued > limit:
            return None
        limits.append(limit - cumulative)
    return min(limits)



def physical(case, profile, mask, bank, spec, mode, charge, size, path, availability, deadline, anchor=0):
    packets = selected_formats(mask, mode)
    if all(fmt == WIDE for fmt in packets):
        return None
    profile = dict(profile, cache_reads={tuple(w): tick for w, tick in case["reads"]})
    words, users, latency = raw_lifetimes(profile, path, bank)
    ready = profile["ready"]
    origin, period = ready[0], case["setting"][-1]
    per_tile = profile["per_tile"]
    returns, epilogue = (32, 16) if path == "winograd" else (8, 4)
    issued = case["compact"]["issued"]
    if availability == "prefix_tap":
        issued = [(when, original[1], original[2]) for when, original in zip(ready, issued, strict=True)]
    # The pair bound grants free computation after the last raw word arrives.
    # The per-packet scenario prices the summaries from the archived gates.
    last_raw = max(words.values())
    service = (256 // size) * spec["observer_group_ticks"] if availability == "packet" else 0
    descriptor = [charge + service + (fmt in NIBBLES) for fmt in packets]
    cursor, releases = 0, []
    for time, (seen, _, _), fmt, cost in zip(ready, issued, packets, descriptor, strict=True):
        if fmt != WIDE:
            gate = max(seen, last_raw, anchor) if availability != "packet" else seen
            cursor = max(cursor, gate) + cost
            time = max(time, cursor)
        releases.append(time)
    publications = earliest_publication(releases, period, origin)
    # The same final deadline already bounds every launch. Grant all modes
    # these relaxed windows so inability to finish is not a window artifact.
    birth = [Window(first, deadline) for first in releases]
    duration = [2 if fmt == WIDE else 1 for fmt in packets]
    sizes = [512 if fmt == WIDE else 128 if fmt in NIBBLES else 256 for fmt in packets]
    starts = issue_immediately(publications, duration)
    milestones = [starts[i] + duration[i] for i in range(per_tile - 1, len(duration), per_tile)]
    last = publication_deadlines(deadline, duration, per_tile, returns, epilogue, origin, period)
    limit = latest_common_gate(ready, issued, descriptor, packets, last)
    finish = output_ready(milestones, returns, epilogue)
    shared_gate = max(last_raw, anchor) if availability != "packet" else 0
    assert (finish <= deadline) == (limit is not None and limit >= shared_gate)
    return (birth, duration, sizes, words, users, latency, period, origin, returns, epilogue, per_tile,
            bank["metadata_slots"] * bank["metadata_bytes"]), finish, limit, last_raw


def calendar(path, case, profile, mask, bank, spec, inherited, previous, charge, size, availability):
    deadline = previous["wide+wide"]["finish"]
    rows = {}
    seen = {}
    for key, base in previous.items():
        modes = key.split("+")
        canonical = tuple("int4" if fmt == "e2m1" else fmt for fmt in modes)
        if canonical in seen:
            rows[key] = seen[canonical]
            continue
        model = physical(case, profile, mask, bank, spec, modes, charge, size, path, availability, deadline)
        if model is None:
            rows[key] = {"status": "wide", "finish": deadline, "bytes": base["bytes_sent"]}
            continue
        parameters, earliest, gate, last_raw = model
        if earliest > deadline:
            value = {"status": "deadline", "earliest": earliest}
        else:
            solution = exact_finish(*parameters, inherited["shared_capacity"], deadline, {})
            value = ({"status": "cap", "earliest": earliest} if solution is None else
                     {"status": "feasible", "earliest": earliest, "finish": solution["finish"],
                      "bytes": sum(parameters[2]), "peak": solution["bytes"]})
        seen[canonical] = rows[key] = dict(value, latest_joint_gate=gate, last_raw=last_raw)
    return rows


def prefix_timing(path, case, profile, mask, bank, spec, base, size, charge, availability, capacity):
    """Reuse the wide first tile; price a concurrent observer and respect its ready time."""
    wide = base["wide+wide"]
    first = wide["matrix_ends"][0]
    returns, epilogue = (32, 16) if path == "winograd" else (8, 4)
    anchor = first + returns + epilogue
    ready = profile["ready"]
    pending = 0
    service = (256 // size) * spec["observer_group_ticks"]
    tap = availability in ("prefix_tap", "prefix_safe")
    # One separately serviced statistic stream, including wide-only packets.
    for raw, (seen, _, _) in zip(ready, case["compact"]["issued"], strict=True):
        release = raw if tap else max(raw, seen)
        pending = max(pending, release) + service
    decision = max(anchor, pending)
    info = dict(anchor=anchor, statistics_ready=pending, decision=decision, deadline=wide["finish"])
    if availability == "prefix_safe":
        # A failed check must still be able to follow the exact all-wide witness.
        # Neither encoding nor publication before the observation can be revised.
        selected = [use and i >= profile["per_tile"] and born >= decision
                    for i, (use, born) in enumerate(zip(mask, wide["births"], strict=True))]
        info["selected"] = [i for i, use in enumerate(selected) if use]
        if not any(selected):
            return info
        mask = selected
    params, earliest, gate, last_raw = physical(case, profile, mask, bank, spec, ("wide", "int8"), charge, size, path,
                                               "prefix_tap" if tap else "prefix", wide["finish"], decision)
    info.update(latest_joint_gate=gate, decision=max(decision, last_raw), earliest=earliest)
    if earliest > wide["finish"]:
        return info
    birth, duration, sizes, words, users, latency, period, origin, r, v, per_tile, reserve = params
    if availability == "prefix_safe":
        if wide["bytes"] + reserve > capacity:
            return dict(info, fallback_peak=wide["bytes"] + reserve)
        assert info["decision"] == decision
        birth = [Window(when, when) if when < decision else Window(max(decision, span.first), span.last)
                 for when, span in zip(wide["births"], birth, strict=True)]
    milestones = internal_deadlines(wide["finish"], 2, r, v)
    milestones[0] = min(first, milestones[0])
    witness, _ = exact(birth, duration, sizes, words, users, latency, period, origin, milestones, per_tile, reserve)
    if witness is not None and witness["bytes"] <= capacity:
        completions = witness["matrix_ends"]
        assert completions[0] + r + v <= anchor
        if availability == "prefix_safe":
            assert [when for when in witness["births"] if when < decision] == [
                when for when in wide["births"] if when < decision]
            assert [when for when in witness["begins"] if when < decision] == [
                when for when in wide["begins"] if when < decision]
        info.update(finish=output_ready(completions, r, v), peak=witness["bytes"], bytes=sum(sizes))
    return info


def prefix_certificate(first_tile, finite_first, second_tile, bias, readout):
    """Enclose the exact first result by reusing the completed wide output."""
    anchored = []
    for (source, error), value in zip(first_tile, finite_first, strict=True):
        tight = Interval(max(source.lo, value - error.hi), min(source.hi, value - error.lo))
        assert tight.lo <= tight.hi
        anchored.append((tight, error))
    return suffix(anchored, second_tile, bias, readout)



def independent_controls():
    # Test the uniform ReLU interval against exhaustive signed lattice values.
    checks = 0
    for lo, hi, left, right, bias in product(range(-3, 4), repeat=5):
        if lo > hi or left > right:
            continue
        _, got = nonlinear(Interval(lo, hi), Interval(left, right), bias)
        values = [relu(x + e - bias) - relu(x - bias) for x, e in product(range(lo, hi + 1), range(left, right + 1))]
        assert (got.lo, got.hi) == (min(values), max(values))
        checks += 1
    return checks


def verdicts(certs, metrics, timing, tolerance, readout):
    targets = {
        "oracle": (lambda truth, bounds: (truth["error"], truth["amplitude"])),
        "signed_supplied": (lambda truth, bounds: (bounds["bound"], truth["amplitude"])),
        "signed": (lambda truth, bounds: (bounds["bound"], bounds["amplitude"])),
        "unsigned": (lambda truth, bounds: (bounds["neutral"], bounds["amplitude"])),
    }
    out = {}
    for name, gauge in targets.items():
        feasible = []
        for mode, clock in timing.items():
            if clock["status"] not in ("wide", "feasible"):
                continue
            truth, bounds = metrics[mode][readout], certs[mode][readout]
            error, amplitude = gauge(truth, bounds)
            if error * tolerance <= amplitude:
                assert truth["error"] * tolerance <= truth["amplitude"]
                feasible.append((clock["bytes"], clock["finish"], mode))
        out[name] = min(feasible, default=None)
    return out


def replay(spec):
    previous = json.loads((ROOT / spec["previous_protocol"]).read_text())
    bank = json.loads((ROOT / previous["banked_protocol"]).read_text())
    parent_path = ROOT / spec["previous_evidence"]
    with ZipFile(parent_path) as source:
        parent = json.loads(gzip.decompress(source.read("cases.json.gz")))
    assert parent["protocol_sha256"] == sha256((ROOT / spec["previous_protocol"]).read_bytes()).hexdigest()
    upstream = json.loads((ROOT / previous["upstream_protocol"]).read_text())
    inputs, lowerings = {}, {}
    for name, key, case, mask, tiles, outputs, _ in witness_inputs(upstream, bank):
        inputs[case["label"][0]] = (tiles, outputs)
        if name.endswith("/coallocated"):
            lowerings[key[0]] = (key[1], case, mask)
    cases, clocks = {}, {}
    for path, (setting, case, mask) in lowerings.items():
        profile = while_live(bank, setting, path)
        assert profile is not None
        per_tile = profile["per_tile"]
        calendar_views = {}
        for size, charge in product(spec["lane_groups"], previous["descriptor_ticks"]):
            base = parent["calendar"][path][str(charge)]
            for availability in ("packet", "pair_lower_bound"):
                calendar_views[size, charge, availability] = calendar(
                    path, case, profile, mask, bank, spec, previous, base, charge, size, availability
                )
        clocks[path] = {"/".join(map(str, key)): value for key, value in calendar_views.items()}
        for size, charge, availability in product(spec["lane_groups"], previous["descriptor_ticks"],
                                                   ("prefix", "prefix_tap", "prefix_safe")):
            clocks[path][f"{size}/{charge}/{availability}"] = prefix_timing(
                path, case, profile, mask, bank, spec, parent["calendar"][path][str(charge)], size, charge,
                availability, previous["shared_capacity"]
            )
        cases[path] = []
        for fixture in parent["cases"][path]:
            tiles, outputs = inputs[fixture["capture"]]
            filters = weights(len(tiles[0]) // 8, outputs, fixture["family"])
            one_ref, one_wide = tile_values(path, tiles[0], mask[:per_tile], filters, outputs, [WIDE])
            assert tuple(fixture["reference"][0]) == one_ref
            for size in spec["lane_groups"]:
                parts = [{mode: tile_certificate(path, tile, mask[i * per_tile:(i + 1) * per_tile], filters,
                                                 outputs, mode, size)
                          for mode in previous["formats"]} for i, tile in enumerate(tiles)]
                for i, per_mode in enumerate(parts):
                    assert all(s.contains(value) for bound in per_mode.values()
                               for (s, _), value in zip(bound, fixture["reference"][i], strict=True))
                metrics = fixture["metrics"]
                certs = {}
                for mode in metrics:
                    left, right = mode.split("+")
                    certs[mode] = {readout: suffix(parts[0][left], parts[1][right], fixture["bias"], readout)
                                   for readout in spec["readouts"]}
                    for readout, bound in certs[mode].items():
                        truth = metrics[mode][readout]
                        assert bound["bound"] <= bound["neutral"]
                        assert bound["bound"] >= truth["error"] and bound["amplitude"] <= truth["amplitude"]
                records = []
                for (group, charge, availability), timing in calendar_views.items():
                    if group != size:
                        continue
                    for k, readout in product(spec["quality_tolerances"], spec["readouts"]):
                        out = verdicts(certs, metrics, timing, k, readout)
                        records.append(dict(charge=charge, availability=availability, k=k, readout=readout, out=out))
                anchored = {}
                for readout in spec["readouts"]:
                    anchored[readout] = prefix_certificate(parts[0][WIDE], one_wide[WIDE], parts[1]["int8"],
                                                           fixture["bias"], readout)
                    bound, truth = anchored[readout], metrics["wide+int8"][readout]
                    assert truth["error"] <= bound["bound"] and bound["amplitude"] <= truth["amplitude"]
                safe = {}
                for charge in previous["descriptor_ticks"]:
                    timing = clocks[path][f"{size}/{charge}/prefix_safe"]
                    if "finish" not in timing:
                        continue
                    chosen = set(timing["selected"])
                    remaining = [i in chosen for i in range(per_tile, len(mask))]
                    compact = tile_certificate(path, tiles[1], remaining, filters, outputs, "int8", size)
                    trial_reference, finite = tile_values(path, tiles[1], remaining, filters, outputs, ["int8"])
                    assert tuple(fixture["reference"][1]) == trial_reference
                    safe[charge] = {}
                    for readout in spec["readouts"]:
                        s = 1 if readout == "sum" else -1
                        true = [relu(a - fixture["bias"]) + s * relu(b - fixture["bias"])
                                for a, b in zip(one_ref, trial_reference, strict=True)]
                        observed = [relu(a - fixture["bias"]) + s * relu(b - fixture["bias"])
                                    for a, b in zip(one_wide[WIDE], finite["int8"], strict=True)]
                        result = prefix_certificate(parts[0][WIDE], one_wide[WIDE], compact, fixture["bias"], readout)
                        assert result["bound"] >= max(abs(a - b) for a, b in zip(true, observed, strict=True))
                        assert result["amplitude"] <= max(UNIT_VALUE, max(map(abs, true)))
                        safe[charge][readout] = result
                conditions = product(previous["descriptor_ticks"], spec["quality_tolerances"], spec["readouts"],
                                     ("prefix", "prefix_tap", "prefix_safe"))
                for charge, k, readout, availability in conditions:
                    timing = clocks[path][f"{size}/{charge}/{availability}"]
                    bound = safe.get(charge, {}).get(readout) if availability == "prefix_safe" else anchored[readout]
                    accepted = bound is not None and bound["bound"] * k <= bound["amplitude"]
                    records.append(dict(charge=charge, availability=availability, k=k, readout=readout,
                                        offered=accepted, compact=accepted and "finish" in timing))
                cases[path].append(dict(capture=fixture["capture"], family=fixture["family"], size=size,
                                        bounds=certs, records=records, anchored=anchored, safe=safe))
        print(path, 'certificate fixtures', len(cases[path]), 'clock grids', len(calendar_views), flush=True)
    return dict(cases=cases, calendar=clocks, parent_sha256=sha256(parent_path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    checks = independent_controls()
    print('independent ReLU controls', checks, flush=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), checks=checks, **replay(json.loads(protocol)))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cases.json.gz").write_bytes(gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
