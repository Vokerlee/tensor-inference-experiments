"""Verify cancellation-safe observer bounds from short residuals."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

from conv_budgeted_issues import biases
from conv_receiver_energy import inputs as convolution_inputs, prepare
from learned_column_observer_inputs import captured
from shift_radius_receivers import dot, moments, output_error, pair_differences, rounded_error
from shift_radius_receivers import rms_visible, shift_radii


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/compact-variance-observer-20261216/protocol.json"
FAMILIES = ("raw_moments", "signed_variance", "signed_intersection", "compact_weight", "shift_square")


def quantizer_step(operands, bits):
    cap = (1 << (bits - 1)) - 1
    needed = max(1, (max(map(abs, operands)) + cap - 1) // cap)
    return 1 << (needed - 1).bit_length()


def lin(a, lo, hi):
    return (a * lo, a * hi) if a >= 0 else (a * hi, a * lo)


def square_lower(lo, hi):
    return 0 if lo <= 0 <= hi else min(lo * lo, hi * hi)


def ceil_bits(number, width):
    shift = max(0, number.bit_length() - width)
    return -(-number >> shift) << shift


def signed_remainder_variance(n, positive, negative):
    """Maximum n*Q-S^2 for sign-constrained unit remainders."""
    pos = min(positive, negative + n // 2)
    neg = min(negative, positive + n // 2)
    return n * (pos + neg) - (pos - neg) ** 2


def shift_square(value):
    """Outward secant of x^2 split at 1.5 times its leading power of two."""
    x = abs(value)
    if not x:
        return 0
    exponent = x.bit_length() - 1
    h = 1 << exponent
    offset = 1 << (2 * exponent)
    hx = x << exponent
    if 2 * x <= 3 * h:
        doubled = ((hx << 2) + hx) - ((offset << 1) + offset)
    else:
        doubled = ((hx << 3) - hx) - ((offset << 2) + (offset << 1))
    return (doubled + 1) >> 1


def nearest(num, den):
    quotient, rem = divmod(num, den)
    return quotient + (2 * rem > den or (2 * rem == den and quotient % 2))


def compact_residual(operand, step, grid):
    """Derive observer fields from the same magnitude remainder as the quantizer."""
    whole, remainder = divmod(abs(operand), step)
    increase = 2 * remainder > step or (2 * remainder == step and whole % 2)
    fraction = nearest(remainder, grid)
    lanes = (step // grid if increase else 0) - fraction
    discarded = fraction * grid - remainder
    sign = (discarded > 0) - (discarded < 0)
    return (lanes, sign) if operand >= 0 else (-lanes, -sign)


def pack(operands, error, step, precision):
    grid = max(1, step >> precision)
    n = len(error)
    rounded, signs = zip(*(compact_residual(x, step, grid) for x in operands), strict=True)
    leftover = [x - grid * z for x, z in zip(error, rounded, strict=True)]
    assert rounded == tuple(nearest(x, grid) for x in error)
    assert signs == tuple((x > 0) - (x < 0) for x in leftover)
    assert 2 * max(map(abs, leftover)) <= grid
    total, spread = moments(rounded)
    square_upper = sum(map(shift_square, rounded))
    spread_shift = 0 if all(value == rounded[0] for value in rounded) else n * square_upper - total * total
    assert spread <= spread_shift
    pos = signs.count(1)
    neg = signs.count(-1)
    rest_spread = signed_remainder_variance(n, pos, neg)
    assert 4 * moments(leftover)[1] <= grid * grid * rest_spread
    lows, highs = zip(*[(x // grid, -(-x // grid)) for x in error], strict=True)
    lo, hi = sum(lows), sum(highs)
    squares = sum(max(a * a, b * b) for a, b in zip(lows, highs, strict=True))
    spread_upper = n * squares - square_lower(lo, hi)
    assert moments(error)[1] <= grid * grid * spread_upper
    width = max(max(map(abs, rounded)).bit_length() + 1, 1)
    state = (width, abs(total).bit_length() + 1, dot(rounded, rounded).bit_length(),
             spread.bit_length(), rest_spread.bit_length(), square_upper.bit_length(),
             spread_shift.bit_length())
    return (grid, total, spread, pos, neg, rest_spread, lo, hi, spread_upper, spread_shift), state


def outward(center, radius, denominator):
    lo, hi = center
    return (lo - radius) // denominator, -(-(hi + radius) // denominator)


def shift_root(a, b):
    return shift_radii(a, b)[-1]


def bounds(n, descriptor, weight, weight_bits):
    grid, total, spread, pos, neg, rest_spread, lo, hi, spread_upper, spread_shift = descriptor
    w_sum, w_spread, w_min, w_max = weight
    raw_center = tuple(grid * value for value in lin(w_sum, lo, hi))
    raw = outward(raw_center, grid * shift_root(spread_upper, w_spread), n)
    center = 2 * w_sum * total
    rounded_radius = 2 * shift_root(spread, w_spread)
    mean_lo, mean_hi = lin(w_sum, -neg, pos)
    rest_lo = n * (pos * min(0, w_min) + neg * min(0, -w_max))
    rest_hi = n * (pos * max(0, w_max) + neg * max(0, -w_min))
    range_box = outward((grid * (center + rest_lo), grid * (center + rest_hi)),
                        grid * rounded_radius, 2 * n)
    variance_box = outward((grid * (center + mean_lo), grid * (center + mean_hi)),
                           grid * (rounded_radius + shift_root(rest_spread, w_spread)), 2 * n)
    short_weight = ceil_bits(w_spread, weight_bits)

    def short_intersection(weighted_spread):
        compact_radius = 2 * shift_root(weighted_spread, short_weight)
        short_range = outward((grid * (center + rest_lo), grid * (center + rest_hi)),
                              grid * compact_radius, 2 * n)
        short_variance = outward((grid * (center + mean_lo), grid * (center + mean_hi)),
                                 grid * (compact_radius + shift_root(rest_spread, short_weight)), 2 * n)
        return max(short_range[0], short_variance[0]), min(short_range[1], short_variance[1])

    both = (max(variance_box[0], range_box[0]), min(variance_box[1], range_box[1]))
    return raw, variance_box, both, short_intersection(spread), short_intersection(spread_shift)


def observer(weights, operands, errors, step, spec, width_stats=None):
    n = len(errors)
    assert 2 * max(map(abs, errors)) <= step
    state, packed = {}, {}
    for precision in spec["residual_fraction_bits"]:
        packed[precision], state[precision] = pack(operands, errors, step, precision)
    if width_stats is not None:
        for precision, width in state.items():
            width_stats.setdefault(precision, Counter())[width] += 1
    result = {"exact_moments": []}
    for precision in packed:
        for method in FAMILIES:
            result[f"{method}/{precision}"] = []
    actual = []
    s, spread = moments(errors)
    for row in weights:
        w_sum, w_spread = moments(row)
        weight = (w_sum, w_spread, min(row), max(row))
        value = dot(row, errors)
        actual.append(value)
        full = outward((s * w_sum,) * 2, shift_root(spread, w_spread), n)
        result["exact_moments"].append(full)
        for precision, summary in packed.items():
            candidates = bounds(n, summary, weight, spec["weight_variance_bits"])
            if summary[3] == summary[4] == 0:
                # The scaled shift radius can round one lattice unit
                # earlier on the smaller grid, so it remains outward.
                assert candidates[0] == candidates[1] == candidates[2]
            assert candidates[3][0] <= candidates[2][0] <= candidates[2][1] <= candidates[3][1]
            assert candidates[4][0] <= candidates[3][0] <= candidates[3][1] <= candidates[4][1]
            for name, box in zip(FAMILIES, candidates, strict=True):
                assert box[0] <= value <= box[1]
                result[f"{name}/{precision}"].append(box)
        assert full[0] <= value <= full[1]
    return actual, result


def add_packets(packets, indices):
    zeros, proto = packets[0]
    result = {name: [(0, 0)] * len(zeros) for name in proto}
    actual = [0] * len(zeros)
    for index in indices:
        values, boxes = packets[index]
        actual = [a + b for a, b in zip(actual, values, strict=True)]
        for name, spans in boxes.items():
            result[name] = [(a + c, b + d) for (a, b), (c, d) in
                            zip(result[name], spans, strict=True)]
    return actual, result


def test(table, name, reference, indices, packets, spec, amplitude, epsilon=None):
    values, boxes = add_packets(packets, indices)
    actual, upper = output_error(name, reference, values, boxes.values())
    assert all(x >= actual for x in upper)
    scores = {}
    for k in spec["tolerance_denominators"]:
        if name == "rms":
            budget = (4 * k * k - 1) * (dot(reference, reference) + epsilon) // (4 * k ** 4)
            visible = rms_visible(reference, values, epsilon, k)
        else:
            budget = amplitude // k
            visible = actual <= budget
        key = f"{name}/{k}"
        decisions = {label: item <= budget for label, item in zip(boxes, upper, strict=True)}
        assert visible or not any(decisions.values())
        scores[key] = dict(**decisions, realized=visible, cases=1)
        table.setdefault(key, Counter()).update(scores[key])
    return scores


def convolution(spec, counters, widths):
    settings, source, named, captures = convolution_inputs()
    assert settings == json.loads((ROOT / spec["convolution_protocol"]).read_bytes())
    records = []
    for case in named:
        key, family, bits, path = case["key"], case["family"], case["bits"], case["path"]
        matrices, operands, errors = prepare(captures[tuple(key)], family, source["active_outputs"], bits, path)
        steps = [quantizer_step(packet, bits) for packet in operands]
        orders = list(zip(matrices, operands, errors, steps, strict=True))
        packet_widths = widths.setdefault(f"{path}/{bits}", {})
        original = [observer(m, x, e, s, spec, packet_widths) for m, x, e, s in orders]
        contrast = [observer(pair_differences(m), x, e, s, spec) for m, x, e, s in orders]
        reference = case["reference"]
        receivers = {"linear": (reference, original), "contrast": (reference, contrast)}
        for mode, bias in biases(reference).items():
            receivers[mode] = ([x + b for x, b in zip(reference, bias, strict=True)], original)
        table = counters.setdefault(f"{path}/{bits}", {})
        selected = {}
        for count in range(1, len(case["order"]) + 1):
            ids = case["order"][:count]
            for name, (ref, packets) in receivers.items():
                decisions = test(table, name, ref, ids, packets, spec, case["amplitude"])
                for label, choices in decisions.items():
                    selection = selected.setdefault(label, {})
                    selection.update({mode: count for mode, value in choices.items()
                                      if mode != "cases" and value})
        records.append(dict(path=path, bits=bits, key=key, family=family, selections=selected))
    return records


def gemm(spec, counters, widths):
    learn = json.loads((ROOT / spec["learned_gemm_protocol"]).read_bytes())
    matrix, vectors, bias, epsilon, info = captured(learn)
    tile = learn["physical_k"]
    records = []
    for row, x in zip(info["selected"], vectors, strict=True):
        baseline = [dot(w, x) + b for w, b in zip(matrix, bias, strict=True)]
        amplitude = max(map(abs, baseline))
        for bits in learn["widths"]:
            name = f"gemm/{bits}"
            table = counters.setdefault(name, {})
            packet_widths = widths.setdefault(name, {})
            packets = []
            for start in range(0, len(x), tile):
                end = start + tile
                block = x[start:end]
                w = [part[start:end] for part in matrix]
                packets.append(observer(w, block, rounded_error(block, bits), quantizer_step(block, bits),
                                        spec, packet_widths))
            for mask in range(1, 1 << len(packets)):
                ids = [i for i in range(len(packets)) if mask & (1 << i)]
                checks = {mode: test(table, mode, baseline, ids, packets, spec, amplitude, epsilon)
                          for mode in ("linear", "relu", "rms")}
                records.append(dict(row=row, bits=bits, mask=mask, checks=checks))
    return records


def controls(spec):
    corners = 0
    for n in range(1, 9):
        for pos, neg in product(range(n + 1), repeat=2):
            if pos + neg > n:
                continue
            oracle = max(n * (p + m) - (p - m) ** 2
                         for p, m in product(range(pos + 1), range(neg + 1)))
            assert oracle == signed_remainder_variance(n, pos, neg)
            corners += 1
    constant = [255] * 256
    packed, _ = pack([-x for x in constant], constant, 1024, 4)
    assert packed[2] == 0 and packed[5] == 256 ** 2 // 4
    assert packed[8] > packed[5] // 4 and moments(constant)[1] == 0
    observed = 0
    for error, weights in product(product(range(-3, 4), repeat=3), product(range(-1, 2), repeat=3)):
        observer([weights], [-x for x in error], error, 64, spec)
        observed += 1
    fused = 0
    for step, precision in product((1, 2, 16, 64), (1, *spec["residual_fraction_bits"])):
        grid = max(1, step >> precision)
        for value in range(-3 * step, 3 * step + 1):
            residual = nearest(value, step) * step - value
            short, sign = compact_residual(value, step, grid)
            assert short == nearest(residual, grid)
            discarded = residual - short * grid
            assert sign == (discarded > 0) - (discarded < 0)
            fused += 1
    square_inputs = [*range(-1024, 1025), *(2 ** i + j for i in (12, 16, 24) for j in (-1, 0, 1))]
    for value in square_inputs:
        square = shift_square(value)
        assert value * value <= square and 24 * (square - 1) <= 25 * value * value
    return dict(sign_counts=corners, operand_weight_pairs=observed, constant_control=True,
                fused_quantizer_remainders=fused, secant_squares=len(square_inputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec = json.loads(PROTOCOL.read_bytes())
    counts, widths = {}, {}
    conv = convolution(spec, counts, widths)
    dense = gemm(spec, counts, widths)
    state = {path: {p: [[*width, count] for width, count in sorted(rows.items())]
                    for p, rows in inputs.items()} for path, inputs in widths.items()}
    report = dict(controls=controls(spec), conv=conv, gemm=dense, counts=counts, state=state)
    output.mkdir(parents=True, exist_ok=False)
    data = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    (output / "cases.json.gz").write_bytes(gzip.compress(data, mtime=0))
    print(json.dumps(dict(cases=len(conv) + len(dense), controls=report["controls"])), flush=True)


if __name__ == "__main__":
    main()
