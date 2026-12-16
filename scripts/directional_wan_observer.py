"""Price and verify shared signed residual projections on fixed Wan receiver cuts."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_budgeted_issues import round_group
from conv_receiver_energy import dot
from learned_wan_receiver_admission import (
    LANES, TAPS, bound_receiver, ceil_ratio, ceil_sqrt, dyadic_radius, files, masks, metrics,
    packets, receive, schedule, view_order, wan_sources, wan_weights,
)
from receiver_certificate_frontier import Interval, envelope, moments, nonlinear
from service_duration_frontier import issue_immediately
from source_reuse_observer import read_archive


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/directional-wan-observer-20261217/protocol.json"


def hadamard(values):
    transformed = list(values)
    step = 1
    while step < len(transformed):
        for start in range(0, len(transformed), 2 * step):
            for i in range(start, start + step):
                a, b = transformed[i], transformed[i + step]
                transformed[i], transformed[i + step] = a + b, a - b
        step *= 2
    return transformed


def basis_order(energy):
    return [0, *sorted(range(1, len(energy)), key=lambda index: (-energy[index], index))]


def prepare(kernels, group):
    patterns, panels = [], []
    shared = [[0] * group for _ in range(LANES // group)]
    for kernel in kernels:
        choices = [[0] * group for _ in range(LANES // group)]
        prepared = []
        for weights in kernel:
            row = []
            for index in range(len(choices)):
                w = weights[index * group:(index + 1) * group]
                beta = hadamard(w)
                q = sum(x * x for x in w)
                assert sum(x * x for x in beta) == group * q
                row.append((min(w), max(w), q, beta))
                for i, value in enumerate(beta):
                    choices[index][i] += value * value
                    shared[index][i] += value * value
            prepared.append(row)
        patterns.append([basis_order(group) for group in choices])
        panels.append(prepared)
    return dict(shared=[basis_order(block) for block in shared], per_block=patterns), panels


def projected(n, source, weight, indexes):
    """Project both vectors on known orthogonal sign rows and bound their tails."""
    sx, ax, energy_x, alpha = source
    low, high, energy_w, beta = weight
    center = sum(alpha[i] * beta[i] for i in indexes)
    a = n * energy_x - sum(alpha[i] ** 2 for i in indexes)
    b = n * energy_w - sum(beta[i] ** 2 for i in indexes)
    assert a >= 0 and b >= 0
    radius = dyadic_radius(a, b)
    contained = envelope((sx, ax), low, high)
    return Interval(max(contained.lo, (center - radius) // n), min(contained.hi, ceil_ratio(center + radius, n)))


def shift_radius(a, b):
    """Choose the optimal dyadic support scale with two threshold comparisons."""
    if not a or not b:
        return 0
    shift = (a.bit_length() - b.bit_length()) // 2

    def compare(power):
        return a - (b << power) if power >= 0 else (a << -power) - b

    if compare(2 * shift + 1) > 0:
        shift += 1
    elif compare(2 * shift - 1) < 0:
        shift -= 1
    if shift >= 0:
        return ceil_ratio(a + (b << (2 * shift)), 1 << (shift + 1))
    return ceil_ratio((a << (-2 * shift)) + b, 1 << (1 - shift))


def projected_family(n, source, weight, indexes, ranks):
    sx, ax, energy_x, alpha = source
    low, high, energy_w, beta = weight
    range_lo = ((low + high) * sx - (high - low) * ax) // 2
    range_hi = ceil_ratio((low + high) * sx + (high - low) * ax, 2)
    a, b = n * energy_x, n * energy_w
    accumulated = taken = 0
    result = []
    for rank in ranks:
        while taken <= rank:
            j = indexes[taken]
            x, w = alpha[j], beta[j]
            accumulated += x * w
            a -= x * x
            b -= w * w
            taken += 1
        radius = shift_radius(a, b)
        result.append((max(range_lo, (accumulated - radius) // n), min(range_hi, ceil_ratio(accumulated + radius, n))))
    return result



def source_info(frames, group):
    data = {}
    for frame, tap in product(range(len(frames)), range(TAPS)):
        x = frames[frame][tap]
        _, error = round_group(x, 8)
        pair = []
        for values in (x, error):
            records = []
            for begin in range(0, LANES, group):
                v = values[begin:begin + group]
                s, a = moments(v)
                records.append((s, a, sum(w * w for w in v), hadamard(v)))
            pair.append(records)
        data[frame, tap] = pair
    return data


def order_for(bases, layout, block, group, rank):
    order = bases["shared"][group] if layout == "shared" else bases["per_block"][block][group]
    return order[:rank + 1]


def prices(bases, layout, group, rank, active):
    """Per-source union of required sign directions, priced across fanout."""
    order = view_order()
    unique = defaultdict(set)
    per_group = defaultdict(set)
    eligible = set(active)
    for i, source in enumerate(order):
        block = i % (3 * TAPS)
        for g in range(LANES // group):
            indexes = order_for(bases, layout, block, g, rank)
            unique[source].update((g, j, "ref") for j in indexes if j)
            if i in eligible:
                unique[source].update((g, j, "err") for j in indexes if j)
            per_group[source, g].update(indexes[1:])
    counts = {source: len(terms) for source, terms in unique.items()}
    terms = rank * (LANES // group)
    return dict(per_source=counts, total=sum(counts.values()), peak=max(counts.values()),
                max_directions_per_group=max(map(len, per_group.values())),
                reference_and_error_additions=sum(counts.values()) * (group - 1),
                coefficient_setup_products=terms)


def expand_intervals(group, source, panels, bases, method, ranks):
    """Evaluate every nested rank in a single pass over each coefficient group."""
    output = [[] for _ in ranks]
    for i, key in enumerate(view_order()):
        block = i % (3 * TAPS)
        xs, ds = source[key]
        columns = [[] for _ in ranks]
        indexes = [order_for(bases, method, block, g, ranks[-1]) for g in range(len(xs))]
        for weights in panels[block]:
            sums = [[0] * 4 for _ in ranks]
            for g, w in enumerate(weights):
                ref = projected_family(group, xs[g], w, indexes[g], ranks)
                err = projected_family(group, ds[g], w, indexes[g], ranks)
                for acc, (lo, hi), (a, b) in zip(sums, ref, err, strict=True):
                    acc[0] += lo
                    acc[1] += hi
                    acc[2] += a
                    acc[3] += b
            for result, (lo, hi, a, b) in zip(columns, sums, strict=True):
                result.append((Interval(lo, hi), Interval(a, b)))
        for result, partial in zip(output, columns, strict=True):
            result.append(partial)
    return dict(zip(ranks, output, strict=True))



def receiver(rows, margins, selected, group, unit, baseline):
    """Keep the original FP32 arithmetic allowance with the new directional intervals."""
    result = []
    terms = 2 * len(rows) - len(selected)
    for j in range(len(rows[0]["wide"])):
        reference, error = Interval(), Interval()
        magnitude = 0
        for i, (row, projected_row) in enumerate(zip(rows, margins, strict=True)):
            x, delta = projected_row[j]
            _, _, wide_mass, compact_mass = row["bounds"][group]["dyadic"]
            reference += x
            if i in selected:
                error += delta
                magnitude += compact_mass[j]
            else:
                magnitude += wide_mass[j]
        eta = 1 << max(0, -150 - unit)
        radius = ceil_ratio(2 * terms * magnitude, 1 << 24) + 2 * terms * eta
        old_ref, old_err = baseline[j]
        finite = error.inflated(radius)
        result.append((Interval(max(reference.lo, old_ref.lo), min(reference.hi, old_ref.hi)),
                       Interval(max(finite.lo, old_err.lo), min(finite.hi, old_err.hi))))
    return result


def temporal_difference_weights(kernels, group):
    """Combine the two exact temporal coefficient views by source identity."""
    panel = len(kernels[0])
    rows = []
    for frame, tap in product(range(4), range(TAPS)):
        minus = kernels[frame * TAPS + tap] if frame < 3 else None
        plus = kernels[(frame - 1) * TAPS + tap] if frame > 0 else None
        multiple = []
        for output in range(panel):
            first = minus[output] if minus is not None else (0,) * LANES
            second = plus[output] if plus is not None else (0,) * LANES
            delta = [p - m for m, p in zip(first, second, strict=True)]
            groups = []
            for begin in range(0, LANES, group):
                w = delta[begin:begin + group]
                groups.append((min(w), max(w), sum(x * x for x in w), hadamard(w)))
            multiple.append(groups)
        rows.append(multiple)
    return rows


def temporal_difference(source, descriptors, bases, rank, group):
    interval = [Interval() for _ in descriptors[0]]
    for i, key in enumerate(product(range(4), range(TAPS))):
        x, _ = source[key]
        for j, weights in enumerate(descriptors[i]):
            interval[j] += sum((projected(group, x[g], w, bases["shared"][g][:rank + 1])
                                for g, w in enumerate(weights)), Interval())
    return interval


def difference_metrics(left, right, linked, refs, measured, floor):
    """Apply ReLU while retaining the correlated linear reference difference."""
    source = []
    error = []
    for j, ((a, da), (b, db), link) in enumerate(zip(left, right, linked, strict=True)):
        y = measured[0][j]
        a = Interval(max(a.lo, y - da.hi), min(a.hi, y - da.lo))
        direct = b + a.signed(-1)
        relative = Interval(max(direct.lo, link.lo), min(direct.hi, link.hi))
        ref = nonlinear(a, relative, 0)[1]
        reachable = a + relative
        tight_b = Interval(max(b.lo, reachable.lo), min(b.hi, reachable.hi))
        ea = nonlinear(a, da, 0)[1]
        eb = nonlinear(tight_b, db, 0)[1]
        actual_ref = max(0, refs[1][j]) - max(0, refs[0][j])
        actual_output = max(0, measured[1][j]) - max(0, measured[0][j])
        source.append(ref)
        error.append(ea + eb.signed(-1))
        assert ref.contains(actual_ref) and error[-1].contains(actual_output - actual_ref)
    reference = tuple(max(0, b) - max(0, a) for a, b in zip(*refs, strict=True))
    output = tuple(max(0, b) - max(0, a) for a, b in zip(*measured, strict=True))
    return dict(bound=max(x.magnitude() for x in error), anchor=max(floor, max(x.lower_magnitude() for x in source)),
                truth=max(abs(a - b) for a, b in zip(reference, output, strict=True)),
                amplitude=max(floor, max(map(abs, reference))))



def timed_menu(spec, previous, bases, method, rank, units, receiver_rate, linked=False):
    order = view_order()
    baseline = issue_immediately(list(range(1, len(order) + 1)), [2] * len(order))
    anchor = baseline[len(order) // 2 - 1] + 2 + 8 + 4
    first = {}
    for i, key in enumerate(order):
        first.setdefault(key, i)
    width = LANES // spec["group"]
    eligible = [i for i in range(len(order) // 2, len(order)) if baseline[i] - 1 >= anchor]
    price = prices(bases, method, spec["group"], rank, eligible)
    moment = {}
    clock = 0
    for key, ready in first.items():
        clock = max(clock, ready) + 1 + ceil_ratio(price["per_source"][key], units)
        moment[key] = clock
    last = {}
    clock = 0
    update = ceil_ratio(previous["outputs"] * width * (rank + 1), receiver_rate)
    required = [*order, *first] if linked else order
    for key in sorted(required, key=lambda x: (moment[x], x)):
        clock = max(clock, moment[key]) + update
        last[key] = clock
    observer = clock + len(previous["prefix_masks"])
    gate = max(observer, anchor)
    records = [(moment[key], last[key], width * spec["source_summary_bytes"] +
                spec["direction_scalar_bytes"] * price["per_source"][key]) for key in first]
    scratch = [(ready, moment[key], 512) for key, ready in first.items()]
    state = [(min(moment.values()), observer, previous["outputs"] * 2 * (3 + 3 * len(previous["prefix_masks"])) * 4)]
    alternatives = {chosen: schedule(order, chosen, gate, baseline, 0, records + scratch + state,
                                     spec["activation_capacity"]) for chosen in masks(order, gate, baseline, previous["prefix_masks"])}
    if not alternatives[()]["allowed"]:
        for row in alternatives.values():
            row["allowed"] = False
    return dict(gate=gate, observer=observer, anchor=anchor, update_ticks=update, choices=alternatives,
                direction_updates=price["total"], direction_additions=price["reference_and_error_additions"],
                peak_directions=price["peak"], max_directions_per_group=price["max_directions_per_group"],
                receiver_direction_products=rank * len(required) * previous["outputs"] * width)


def rank_floor(kernels, group, ranks):
    """Integer Gram lower bounds on residual weight energy for any rank."""
    records = []
    for block, weights in enumerate(kernels):
        # One predetermined contiguous group in every learned kernel block.
        head = [row[:group] for row in weights]
        columns = list(zip(*head, strict=True))
        gram = [[dot(a, b) for b in columns] for a in columns]
        trace = sum(row[i] for i, row in enumerate(gram))
        square_trace = sum(value * value for row in gram for value in row)
        assert trace > 0 and square_trace > 0
        uniform_half = ceil_ratio(9 * trace * trace, 16 * square_trace)
        records.append(dict(block=block, trace=trace, square_trace=square_trace,
                            half_radius_minimum_rank=uniform_half,
                            lower={str(r): max(0, trace - ceil_sqrt(r * square_trace)) for r in ranks}))
    return records



def component_oracle(left, right, refs, measured, floor):
    # Diagnostic: exact finite preactivation errors, same remaining reference
    # intervals and ReLU data. Never used to choose a physical format.
    fixed = []
    for bounds, ref, got in zip((left, right), refs, measured, strict=True):
        fixed.append([(x, Interval(y - z, y - z)) for (x, _), y, z in zip(bounds, got, ref, strict=True)])
    return metrics(*fixed, refs, measured, floor)


def analyze(frames, kernels, panels, bases, linked_weights, unit, spec, menus, fixed_masks, floor_power):
    source = source_info(frames, spec["group"])
    descriptor = {}
    # Reuse the identical baseline dyadic metadata and finite arithmetic.
    for size in (spec["group"],):
        descriptor[size] = [tuple(tuple((low, high, beta[0], q) for low, high, q, beta in row)
                                  for row in block) for block in panels]
    raw = packets(frames, kernels, descriptor, [spec["group"]])
    left_reference, left_wide = receive(raw[0], (), unit)
    half = len(raw[0])
    candidates = set(fixed_masks)
    for menu in menus.values():
        candidates.update(mask for mask, item in menu["choices"].items() if item["allowed"])
    finite = {}
    for mask in candidates:
        select = tuple(i - half for i in mask)
        reference, realized = receive(raw[1], select, unit)
        finite[mask] = ((left_reference, reference), (left_wide, realized))
    floor = 1 << (floor_power - unit)
    quality = {}
    base_left = bound_receiver(raw[0], (), spec["group"], "dyadic", unit)
    sides = {mask: tuple(i - half for i in mask) for mask in candidates}
    base_right = {mask: bound_receiver(raw[1], chosen, spec["group"], "dyadic", unit)
                  for mask, chosen in sides.items()}
    for method in spec["static_layouts"]:
        positive = [rank for rank in spec["ranks"] if rank]
        ranked = expand_intervals(spec["group"], source, panels, bases, method, positive)
        if method == "shared":
            ranked[0] = None
        for rank, margins in ranked.items():
            left = receiver(raw[0], margins[:half], (), spec["group"], unit, base_left) if rank else base_left
            linked = temporal_difference(source, linked_weights, bases, rank, spec["group"]) if method == "shared" else None
            results = {}
            for mask, chosen in sides.items():
                right = receiver(raw[1], margins[half:], chosen, spec["group"], unit, base_right[mask]) if rank else base_right[mask]
                ref, measured = finite[mask]
                data = metrics(left, right, ref, measured, floor)
                exact_error = component_oracle(left, right, ref, measured, floor)
                result = dict(metrics=data, known_component=exact_error)
                if linked is not None:
                    result["linked"] = difference_metrics(left, right, linked, ref, measured, floor)
                    assert result["linked"]["truth"] == data["difference"]["truth"]
                    assert result["linked"]["amplitude"] == data["difference"]["amplitude"]
                results[",".join(map(str, mask))] = result
            quality[f"{method}/{rank}"] = results
    return quality


def independent_controls():
    tests = 0
    n = 4
    for x, w in product(product(range(-1, 2), repeat=n), repeat=2):
        sx, ax = moments(x)
        state = (sx, ax, sum(v * v for v in x), hadamard(x))
        receiver_state = (min(w), max(w), sum(v * v for v in w), hadamard(w))
        for r in range(n):
            result = projected(n, state, receiver_state, range(r + 1))
            assert projected_family(n, state, receiver_state, tuple(range(n)), [r]) == [(result.lo, result.hi)]
            assert result.contains(dot(x, w))
            if r == n - 1:
                assert result.lo == result.hi == dot(x, w)
        tests += 1
    for a, b in product(range(1, 41), repeat=2):
        assert shift_radius(a, b) == dyadic_radius(a, b)
        tests += 1
    return tests


def replay(spec, phase):
    previous = json.loads((ROOT / spec["wan_protocol"]).read_text())
    parent = read_archive(spec["wan_evidence"])
    assert parent["protocol_sha256"] == sha256((ROOT / spec["wan_protocol"]).read_bytes()).hexdigest()
    verified = files(previous)
    results, prepared, calendars, geometry = [], {}, {}, {}
    samples = {(case["call"], case["temporal_pair"], case["position"]): case for case in parent["cases"]}
    checks = independent_controls()
    print("independent directional controls", checks, flush=True)
    pairs = previous["pairs"] if phase is None else previous["pairs"][phase::2]
    for layer, call in pairs:
        if layer not in prepared:
            weights = verified[f'{previous["weights"]}/layer{layer:03d}-weights.npz']
            kernels, unit = wan_weights(weights, previous["outputs"])
            bases, panels = prepare(kernels, spec["group"])
            linked_weights = temporal_difference_weights(kernels, spec["group"])
            prepared[layer] = kernels, unit, bases, panels, linked_weights
            geometry[layer] = rank_floor(kernels, spec["group"], [r + 1 for r in spec["ranks"]])
            menus = {}
            for method, rank, units, rate in product(spec["static_layouts"], spec["ranks"],
                                                     spec["directions_per_tick"], spec["receiver_terms_per_tick"]):
                if method == "per-block" and rank == 0:
                    continue
                key = f"{method}/{rank}/{units}/{rate}"
                menus[key] = timed_menu(spec, previous, bases, method, rank, units, rate)
                if method == "shared":
                    menus[key + "/linked"] = timed_menu(spec, previous, bases, method, rank, units, rate, linked=True)
            calendars[layer] = menus
        kernels, unit, bases, panels, linked_weights = prepared[layer]
        for pair, pos, frames in wan_sources(verified[f'{previous["capture"]}/samples/call-{call:04d}.npz'], previous["positions"]):
            original = samples[call, pair, pos]["prefix_choices"][spec["case_grid"]]
            fixed_masks = [tuple(row["selected"]) for row in original]
            data = analyze(frames, kernels, panels, bases, linked_weights, unit, spec, calendars[layer], fixed_masks,
                           previous["amplitude_floor_power"])
            for row in original:
                key = ",".join(map(str, row["selected"]))
                assert data["shared/0"][key]["metrics"] == row["metrics"]
            results.append(dict(layer=layer, call=call, temporal_pair=pair, position=pos,
                                fixed_masks=fixed_masks, quality=data))
        print("matched directional cases", call, len(results), flush=True)
    return dict(checks=checks, cases=results, geometry=geometry, calendars={
        str(layer): {key: {**{k: v for k, v in menu.items() if k != "choices"},
                           "choices": {",".join(map(str, choice)): row for choice, row in menu["choices"].items()}}
                     for key, menu in layer_rows.items()} for layer, layer_rows in calendars.items()
    })


def combine(prefix, protocol):
    fragments = [json.loads(gzip.decompress((prefix / str(i) / "cases.json.gz").read_bytes())) for i in range(2)]
    first, second = fragments
    assert all(f["protocol_sha256"] == sha256(protocol).hexdigest() for f in fragments)
    assert first["checks"] == second["checks"] and first["calendars"] == second["calendars"]
    assert first["geometry"] == second["geometry"]
    cases = first["cases"] + second["cases"]
    identity = {(r["call"], r["position"], r["temporal_pair"]) for r in cases}
    assert len(identity) == len(cases) == 24
    return dict(first, cases=sorted(cases, key=lambda row: (row["call"], row["temporal_pair"], row["position"])))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=(0, 1), type=int)
    parser.add_argument("--combine", type=Path)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    if args.combine is not None:
        record = combine(args.combine, protocol)
    else:
        record = dict(protocol_sha256=sha256(protocol).hexdigest(), **replay(json.loads(protocol), args.phase))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cases.json.gz").write_bytes(gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
