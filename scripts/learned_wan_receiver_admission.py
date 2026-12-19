"""Compare local and receiver-directed admission on matched Wan operand archives."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from math import isqrt
from pathlib import Path
import struct
from zipfile import ZipFile

from compact_observer_feeder import peak
from conv_budgeted_issues import round_group
from conv_finite_format import rn, ordered_sum
from conv_lattice_promotion import raw_integer
from conv_receiver_energy import dot
from receiver_certificate_frontier import Interval, envelope, moments, nonlinear
from service_duration_frontier import issue_immediately, output_ready
from whole_receiver_data import npy


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/learned-wan-receiver-admission-20261217/protocol.json"
LANES = 256
TAPS = 9
FRAMES = 4
SOURCE_UNIT = -133


def files(spec):
    verified = {}
    for filename, digest in spec["files"].items():
        value = (ROOT / filename).read_bytes()
        assert sha256(value).hexdigest() == digest
        verified[filename] = value
    return verified


def read_npz(blob, name):
    with ZipFile(io.BytesIO(blob)) as archive:
        return npy(archive.read(name + ".npy"))


def wan_weights(blob, outputs):
    code_header, encoded = read_npz(blob, "codes")
    exponent_header, raw_exponents = read_npz(blob, "exponents")
    assert code_header["descr"] == "|i1" and code_header["shape"] == (3, 2304, 256)
    assert exponent_header["descr"] == "<i4" and exponent_header["shape"] == (9, 256)
    coefficients = memoryview(encoded).cast("b")
    exponents = [struct.unpack_from("<256i", raw_exponents, (tap * 256) * 4)[:outputs] for tap in range(TAPS)]
    basis = min(value for group in exponents for value in group)
    kernels = []
    for frame, tap in product(range(3), range(TAPS)):
        offset = (frame * 2304 + tap * LANES) * 256
        kernels.append(tuple(tuple(coefficients[offset + k * 256 + out] << (exponents[tap][out] - basis)
                                   for k in range(LANES)) for out in range(outputs)))
    return kernels, SOURCE_UNIT + basis


def wan_source_words(blob, positions):
    source_header, payload = read_npz(blob, "source")
    position_header, raw_positions = read_npz(blob, "positions")
    assert source_header["descr"] == "<f4" and source_header["shape"] == (2, 4, 8, 2304)
    assert position_header["descr"] == "<i8" and position_header["shape"] == (8,)
    loc = struct.unpack("<8q", raw_positions)
    for pair, pos in product(range(2), positions):
        frames = []
        for f in range(FRAMES):
            offset = (((pair * FRAMES + f) * 8 + pos) * 2304) * 4
            values = struct.unpack_from("<2304I", payload, offset)
            assert all((value & 65535) == 0 for value in values)
            frames.append(tuple(tuple(values[9 * ch + tap] >> 16 for ch in range(LANES))
                                for tap in range(TAPS)))
        yield pair, loc[pos], tuple(frames)


def wan_sources(blob, positions):
    for pair, location, frames in wan_source_words(blob, positions):
        yield pair, location, tuple(
            tuple(tuple(map(raw_integer, packet)) for packet in frame)
            for frame in frames
        )


def ceil_sqrt(value):
    bottom = isqrt(value)
    return bottom + (bottom * bottom < value)


def ceil_ratio(numerator, denominator):
    return -(-numerator // denominator)


def dyadic_radius(mass, spread):
    """Bound a square root by testing the closest power-of-two scalings."""
    if not mass or not spread:
        return 0
    base = (mass.bit_length() - spread.bit_length()) // 2
    candidates = []
    for shift in range(base - 1, base + 2):
        if shift >= 0:
            candidates.append(ceil_ratio(mass + (spread << (2 * shift)), 1 << (shift + 1)))
        else:
            candidates.append(ceil_ratio((mass << (-2 * shift)) + spread, 1 << (1 - shift)))
    return min(candidates)



def support_moment(state, descriptor, method):
    n, sx, ax, qx = state
    small, large, sw, qw = descriptor
    range_bound = envelope((sx, ax), small, large)
    if method == "range":
        return range_bound
    mass = n * qx - sx * sx
    spread = n * qw - sw * sw
    radius = dyadic_radius(mass, spread) if method == "dyadic" else ceil_sqrt(mass * spread)
    cs = Interval((sx * sw - radius) // n, ceil_ratio(sx * sw + radius, n))
    return Interval(max(range_bound.lo, cs.lo), min(range_bound.hi, cs.hi))


def group_moments(values, size):
    result = []
    for i in range(0, len(values), size):
        row = values[i:i + size]
        s, a = moments(row)
        result.append((len(row), s, a, sum(x * x for x in row)))
    return result


def weight_descriptors(kernels, sizes):
    return {
        size: [tuple(tuple((min(row[i:i + size]), max(row[i:i + size]), sum(row[i:i + size]),
                           sum(x * x for x in row[i:i + size]))
                          for i in range(0, len(row), size))
                     for row in block) for block in kernels]
        for size in sizes
    }


def packets(frames, kernels, descriptors, sizes):
    rows = []
    for t in (0, 1):
        block_rows = []
        for dt, tap in product(range(3), range(TAPS)):
            block = dt * TAPS + tap
            raw = frames[t + dt][tap]
            _, delta = round_group(raw, 8)
            narrow = [a + b for a, b in zip(raw, delta, strict=True)]
            weights = kernels[block]
            wide = [(dot(raw[:128], w[:128]), dot(raw[128:], w[128:])) for w in weights]
            compact = [dot(narrow, w) for w in weights]
            bounds = {}
            for size in sizes:
                a = group_moments(raw, size)
                b = group_moments(delta, size)
                bounds[size] = {}
                for method in ("range", "joint", "dyadic"):
                    ref, residual, wide_mass, compact_mass = [], [], [], []
                    for d in descriptors[size][block]:
                        src = sum((support_moment(x, w, method) for x, w in zip(a, d, strict=True)), Interval())
                        err = sum((support_moment(x, w, method) for x, w in zip(b, d, strict=True)), Interval())
                        ref.append(src)
                        residual.append(err)
                        max_weights = [max(abs(w[0]), abs(w[1])) for w in d]
                        wide_mass.append(sum(m * pair[2] for m, pair in zip(max_weights, a, strict=True)))
                        compact_mass.append(sum(m * (x[2] + y[2]) for m, x, y in zip(max_weights, a, b, strict=True)))
                    bounds[size][method] = ref, residual, wide_mass, compact_mass
            block_rows.append(dict(wide=wide, compact=compact, bounds=bounds))
        rows.append(block_rows)
    return rows


def receive(rows, selected, unit):
    output = []
    exact = []
    def fp(value):
        return rn(value, 24, -149, unit)
    for j in range(len(rows[0]["wide"])):
        terms = []
        ref = 0
        for i, row in enumerate(rows):
            ref += sum(row["wide"][j])
            terms.extend((row["compact"][j],) if i in selected else row["wide"][j])
        exact.append(ref)
        output.append(ordered_sum(terms, fp))
    return tuple(exact), tuple(output)


def bound_receiver(rows, selected, size, method, unit):
    outputs = len(rows[0]["wide"])
    result = []
    terms = 2 * len(rows) - len(selected)
    for j in range(outputs):
        center, error, mass = Interval(), Interval(), 0
        for i, block in enumerate(rows):
            a, b, wide, narrow = block["bounds"][size][method]
            center += a[j]
            if i in selected:
                error += b[j]
                mass += narrow[j]
            else:
                mass += wide[j]
        eta = 1 << max(0, -150 - unit)
        # For at most 54 FP32 additions with no overflow, a conservative
        # absolute bound is 2*n*(2^-24 times mass + half a subnormal).
        radius = ceil_ratio(2 * terms * mass, 1 << 24) + 2 * terms * eta
        result.append((center, error.inflated(radius)))
    return result


def prefix_bounds(rows, prefix, size, method, unit):
    """Replace the reference prefix interval by its already computed wide accumulator."""
    if not prefix:
        return None
    _, observed = receive(rows[:prefix], (), unit)
    partial = bound_receiver(rows[:prefix], (), size, method, unit)
    return tuple((value, error.magnitude()) for value, (_, error) in zip(observed, partial, strict=True))


def anchored_receiver(rows, selected, size, method, unit, prefix, visible):
    if not prefix:
        return bound_receiver(rows, selected, size, method, unit)
    result = []
    baseline = bound_receiver(rows, selected, size, method, unit)
    for j, ((value, radius), (_, residual)) in enumerate(zip(visible, baseline, strict=True)):
        remaining = sum((block["bounds"][size][method][0][j] for block in rows[prefix:]), Interval())
        result.append((Interval(value - radius, value + radius) + remaining, residual))
    return result



def joined(left, right, mode):
    if mode == "local":
        return left + right
    out = []
    sign = 1 if mode == "sum" else -1
    for (a, ea), (b, eb) in zip(left, right, strict=True):
        a, ea = nonlinear(a, ea, 0)
        b, eb = nonlinear(b, eb, 0)
        out.append((a + b.signed(sign), ea + eb.signed(sign)))
    return out


def true_cut(pred, mode):
    left, right = pred
    if mode == "local":
        return left + right
    sign = 1 if mode == "sum" else -1
    return tuple(max(0, x) + sign * max(0, y) for x, y in zip(left, right, strict=True))


def metrics(left, right, ref, got, floor):
    # The first full wide vector is a causally available anchor.
    anchored = []
    for (src, error), value, exact_value in zip(left, got[0], ref[0], strict=True):
        candidate = Interval(max(src.lo, value - error.hi), min(src.hi, value - error.lo))
        assert candidate.contains(exact_value)
        anchored.append((candidate, error))
    modes = {}
    for mode in ("local", "sum", "difference"):
        boxes = joined(anchored, right, mode)
        exact, finite = true_cut(ref, mode), true_cut(got, mode)
        for (src, err), wanted, value in zip(boxes, exact, finite, strict=True):
            assert src.contains(wanted) and err.contains(value - wanted)
        truth = max(abs(a - b) for a, b in zip(exact, finite, strict=True))
        amplitude = max(floor, max(map(abs, exact)))
        bound = max(error.magnitude() for _, error in boxes)
        anchor = max(floor, max(value.lower_magnitude() for value, _ in boxes))
        modes[mode] = dict(truth=truth, amplitude=amplitude, bound=bound, anchor=anchor)
    return modes


def view_order():
    return [(t + dt, tap) for t, dt, tap in product(range(2), range(3), range(TAPS))]


def observer_calendar(order, groups, rate, method, outputs, menus, state_bytes, source_units=1):
    """Price a FIFO per-source tap and a bounded receiver bound updater."""
    source = {}
    for i, view in enumerate(order):
        source.setdefault(view, i)
    moment = {}
    now = 0
    for key, when in source.items():
        now = max(now, when) + ceil_ratio(groups, source_units)
        moment[key] = now
    clock = 0
    last = {}
    per_update = ceil_ratio(outputs * groups, rate) * (2 if method == "joint" else 1)
    for view in sorted(order, key=lambda x: (moment[x], x)):
        clock = max(moment[view], clock) + per_update
        last[view] = clock
    descriptors = [(moment[key], last[key], groups * state_bytes) for key in source]
    scratch = [(source[key], moment[key], 512) for key in source]
    certificate = [(min(moment.values()), clock + menus, outputs * 2 * (3 + 3 * menus) * 4)]
    return dict(observed=clock + menus, state=descriptors + scratch + certificate, update_ticks=per_update)


def schedule(order, chosen, gate, baseline, charge, observer, capacity):
    n = len(order)
    per_tile = n // 2
    duration = [1 if i in chosen else 2 for i in range(n)]
    ready = [i + 1 for i in range(n)]
    descriptor = gate
    for i in sorted(chosen):
        descriptor += charge
        ready[i] = max(ready[i], descriptor + 1)
    starts = issue_immediately(ready, duration)
    assert [t for t in starts if t < gate] == [t for t in baseline if t < gate]
    finish = output_ready([starts[per_tile - 1] + 2, starts[-1] + duration[-1]], 8, 4)
    deadline = output_ready([baseline[per_tile - 1] + 2, baseline[-1] + 2], 8, 4)
    # Materialize each packet just in time. Hold each unique ingress
    # source until its last use. Both fallback branches pay the observer.
    first, last = {}, {}
    for j, view in enumerate(order):
        first.setdefault(view, j)
        last[view] = starts[j]
    epochs = [(start, last[w], 512) for w, start in first.items()]
    epochs += [(starts[i], starts[i] + duration[i], duration[i] * 256) for i in range(n)]
    peak_bytes = peak(epochs + observer)
    assert all(starts[i] >= i + 1 for i in range(n))
    return dict(finish=finish, deadline=deadline, bytes=256 * sum(duration), peak=peak_bytes,
                allowed=finish <= deadline and peak_bytes <= capacity)


def masks(order, gate, baseline, sizes):
    eligible = [i for i in range(len(order) // 2, len(order)) if baseline[i] - 1 >= gate]
    used = set()
    for count in sizes:
        choice = tuple(eligible[-count:]) if count else ()
        if choice not in used:
            used.add(choice)
            yield choice


def evaluate(frames, kernels, descriptors, unit, spec, menus, prefixes):
    rows = packets(frames, kernels, descriptors, spec["group_sizes"])
    first_ref, first_value = receive(rows[0], (), unit)
    floor = 1 << (spec["amplitude_floor_power"] - unit)
    finite, certs, cached = {}, {}, {}
    all_masks = set(choice for menu in menus.values() for choice in menu["choices"])
    for choice in sorted(all_masks):
        second = tuple(i - len(rows[0]) for i in choice)
        second_ref, second_value = receive(rows[1], second, unit)
        finite[choice] = ((first_ref, second_ref), (first_value, second_value))
    for name, menu in menus.items():
        size, method = menu["group"], menu["method"]
        left = bound_receiver(rows[0], (), size, method, unit)
        certs[name] = []
        for choice, timing in menu["choices"].items():
            key = size, method, choice
            if key not in cached:
                second = tuple(i - len(rows[0]) for i in choice)
                right = bound_receiver(rows[1], second, size, method, unit)
                ref, got = finite[choice]
                cached[key] = metrics(left, right, ref, got, floor)
            certs[name].append(dict(metrics=cached[key], selected=choice, **timing))
    enriched = {}
    seen = {}
    left_cache = {}
    visible_cache = {}
    for key, menu in prefixes.items():
        size, method, prefix = menu["group"], menu["method"], menu["prefix"]
        physical = menu["choices"]
        if not any(choice and timing["allowed"] for choice, timing in physical.items()):
            continue
        if (size, method) not in left_cache:
            left_cache[size, method] = bound_receiver(rows[0], (), size, method, unit)
        if (size, method, prefix) not in visible_cache:
            visible_cache[size, method, prefix] = prefix_bounds(rows[1], prefix, size, method, unit)
        left = left_cache[size, method]
        visible = visible_cache[size, method, prefix]
        enriched[key] = []
        for choice, timing in physical.items():
            if not timing["allowed"]:
                continue
            if choice not in finite:
                second = tuple(i - len(rows[0]) for i in choice)
                second_ref, second_value = receive(rows[1], second, unit)
                finite[choice] = ((first_ref, second_ref), (first_value, second_value))
            point = (size, method, prefix, choice)
            if point not in seen:
                second = tuple(i - len(rows[0]) for i in choice)
                assert all(i >= prefix for i in second)
                ref, got = finite[choice]
                plain = bound_receiver(rows[1], second, size, method, unit)
                anchored = anchored_receiver(rows[1], second, size, method, unit, prefix, visible)
                seen[point] = dict(metrics=metrics(left, anchored, ref, got, floor),
                                   without_prefix=metrics(left, plain, ref, got, floor))
            enriched[key].append(dict(selected=choice, **timing, **seen[point]))
    return certs, enriched


def menu_grid(spec):
    order = view_order()
    baseline = issue_immediately(list(range(1, len(order) + 1)), [2] * len(order))
    anchor = baseline[len(order) // 2 - 1] + 2 + 8 + 4
    configs = {}
    for size, method, rate, charge in product(spec["group_sizes"], ("range", "joint", "dyadic"),
                                              spec["observer_output_rates"], spec["descriptor_ticks"]):
        observer = observer_calendar(order, LANES // size, rate, method, spec["outputs"],
                                     len(spec["masks"]), spec["group_state_bytes"])
        gate = max(observer["observed"], anchor)
        choices = {chosen: schedule(order, chosen, gate, baseline, charge, observer["state"],
                                    spec["activation_capacity"])
                   for chosen in masks(order, gate, baseline, spec["masks"])}
        if not choices[()]["allowed"]:
            for row in choices.values():
                row["allowed"] = False
        configs[f"{size}/{method}/{rate}/{charge}"] = dict(group=size, method=method, gate=gate,
                                                            observer=observer["observed"], anchor=anchor,
                                                            update_ticks=observer["update_ticks"], choices=choices)
    return configs


def prefix_grid(spec):
    order = view_order()
    baseline = issue_immediately(list(range(1, len(order) + 1)), [2] * len(order))
    half = len(order) // 2
    anchor = baseline[half - 1] + 2 + 8 + 4
    configs = {}
    axis = product(spec["group_sizes"], ("range", "dyadic"), spec["activation_capacities"],
                   spec["prefix_packets"], spec["prefix_export_ticks"], spec["descriptor_ticks"])
    for size, method, cap, prefix, export, charge in axis:
        # Model a parallel group observer. The exact-root path remains a
        # numerical control in the first experiment, not an assumed fast unit.
        observer = observer_calendar(order, LANES // size, spec["prefix_update_rate"], method, spec["outputs"],
                                     len(spec["prefix_masks"]), spec["group_state_bytes"], spec["source_group_units"])
        prefix_ready = baseline[half + prefix - 1] + 2 + export if prefix else anchor
        gate = max(observer["observed"], anchor, prefix_ready)
        events = observer["state"] + ([(prefix_ready - export, gate + 1, 512)] if prefix else [])
        choices = {chosen: schedule(order, chosen, gate, baseline, charge, events, cap)
                   for chosen in masks(order, gate, baseline, spec["prefix_masks"])}
        if not choices[()]["allowed"]:
            for row in choices.values():
                row["allowed"] = False
        key = f"{cap}/{size}/{method}/{prefix}/{export}/{charge}"
        configs[key] = dict(group=size, method=method, gate=gate, prefix=prefix, prefix_ready=prefix_ready,
                            anchor=anchor, observer=observer["observed"], extra_output_bytes=512 if prefix else 0,
                            choices=choices)
    return configs



def discrepancy(rows, quality, t):
    for row in rows:
        metric = row["metrics"][quality]
        assert metric["bound"] >= metric["truth"] and metric["anchor"] <= metric["amplitude"]
    selective = [row for row in rows if row["allowed"] and
                 row["metrics"][quality]["bound"] * t <= row["metrics"][quality]["anchor"]]
    return min(selective, key=lambda row: (row["bytes"], row["finish"], row["selected"]), default=None)


def independent_control():
    checks = 0
    for x, w in product(product(range(-2, 3), repeat=2), repeat=2):
        sx, ax = moments(x)
        descriptor = (min(w), max(w), sum(w), sum(z * z for z in w))
        stats = (2, sx, ax, sum(z * z for z in x))
        exact = support_moment(stats, descriptor, "joint")
        shifted = support_moment(stats, descriptor, "dyadic")
        assert shifted.contains(exact.lo) and shifted.contains(exact.hi)
        assert shifted.contains(dot(x, w))
        checks += 1
    for a, b in product(range(1, 41), repeat=2):
        radius = dyadic_radius(a, b)
        assert radius * radius >= a * b
        assert 8 * (radius - 1) ** 2 <= 9 * a * b
        checks += 1
    return checks


def replay(spec):
    verified = files(spec)
    capture_data = gzip.decompress(verified[spec["capture"] + "/report.json.gz"])
    capture = json.loads(capture_data)
    coefficient = json.loads(gzip.decompress(verified[spec["weights"] + "/report.json.gz"]))
    assert coefficient["capture_sha256"] == sha256(capture_data).hexdigest()
    banks = {}
    result = []
    floor_controls = independent_control()
    print("independent interval checks", floor_controls, flush=True)
    by_cap = {cap: menu_grid(dict(spec, activation_capacity=cap)) for cap in spec["activation_capacities"]}
    menus = {f"{cap}/{name}": val for cap, configured in by_cap.items() for name, val in configured.items()}
    prefixes = prefix_grid(spec)
    for layer, call in spec["pairs"]:
        native = capture["calls"][call]
        static = coefficient["layers"][layer]
        assert native["layer"] == static["layer"] and native["input_shape"][1] == LANES
        assert native["kernel"] == [3, 3, 3] and native["groups"] == 1
        coefficient_name = spec["weights"] + "/" + static["file"]
        assert sha256(verified[coefficient_name]).hexdigest() == static["sha256"]
        if layer not in banks:
            kernels, unit = wan_weights(verified[coefficient_name], spec["outputs"])
            banks[layer] = kernels, unit, weight_descriptors(kernels, spec["group_sizes"])
        kernels, unit, descriptors = banks[layer]
        name = spec["capture"] + "/" + native["arrays"]
        assert sha256(verified[name]).hexdigest() == native["arrays_sha256"]
        for pair, position, frames in wan_sources(verified[name], spec["positions"]):
            evidence, peek = evaluate(frames, kernels, descriptors, unit, spec, menus, prefixes)
            select = {key: {str(t): {cut: discrepancy(rows, cut, t) for cut in ("local", "sum", "difference")}
                            for t in spec["tolerance_denominators"]} for key, rows in evidence.items()}
            result.append(dict(call=call, layer=native["layer"], temporal_pair=pair, position=position,
                               alternatives=evidence, selected=select, prefix_choices=peek))
        print("matched Wan call", call, native["layer"], "cases", len(result), flush=True)
    calendars = {key: {**{k: v for k, v in info.items() if k != "choices"},
                       "choices": {",".join(map(str, k)): v for k, v in info["choices"].items()}}
                 for key, info in menus.items()}
    prefix_info = {key: {k: v for k, v in info.items() if k != "choices"} for key, info in prefixes.items()}
    return dict(cases=result, calendars=calendars, prefix_calendars=prefix_info, checks=floor_controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    record = dict(protocol_sha256=sha256(protocol).hexdigest(), **replay(json.loads(protocol)))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cases.json.gz").write_bytes(gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
