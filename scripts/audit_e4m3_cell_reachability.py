"""Bound receiving errors and test exact same-message alternatives for E4M3."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from itertools import product
import gzip
import json
from pathlib import Path

from audit_causal_affine_exclusion import BOOKS, FINE, TILE, ceil_div, ceil_root, dot, dyadic_step, encode_source, energy
from audit_paid_residual_route import add_round, bf16_exact, delta, enough, passes, port_allowance, prepare_weights
from audit_residual_only_probes import linear_passes, pair, receiver_weights, relative_enough
from learned_column_observer_inputs import PROTOCOL, captured


BOOK = BOOKS["E4M3"]
DIVISORS = (16, 32, 64, 128)


def ranges(codes, step, low, high):
    """Outer component intervals around the decoded E4M3 values."""
    intervals = []
    for q in codes:
        code = bisect_left(BOOK, abs(q) // step)
        assert BOOK[code] * step == abs(q)
        left = (BOOK[code - 1] - BOOK[code]) * step // 2 if code else -step // 2
        right = ceil_div((BOOK[code + 1] - BOOK[code]) * step, 2) if code + 1 < len(BOOK) else 0
        if q < 0:
            left, right = -right, -left
        intervals.append((max(low - q, left), min(high - q, right)))
    return intervals


def clipped_upper(weights, caps, radius, norm, power):
    """Upper support on one orthant with a shared squared-norm cap."""
    numerator = norm * norm * power
    for weight, cap in zip(weights, caps, strict=True):
        ar = weight * radius
        mc = norm * cap
        numerator += mc * (2 * ar - mc) if ar >= mc else ar * ar
    return ceil_div(numerator, 2 * radius * norm)


def support(weights, cells, power):
    radius = ceil_root(power)
    norm = ceil_root(energy(weights))
    if not radius or not norm:
        return (0, 0), (0, 0)
    magnitude = list(map(abs, weights))
    circle = ceil_root(power * energy(weights))
    box, clipped = [], []
    for sense in (1, -1):
        caps = [max(0, upper if sense * a >= 0 else -lower)
                for a, (lower, upper) in zip(weights, cells, strict=True)]
        corner = dot(magnitude, caps)
        box.append(corner)
        clipped.append(min(corner, circle, clipped_upper(magnitude, caps, radius, norm, power)))
    return tuple(box), tuple(clipped)


def image_bounds(weights, cells, powers, allowance):
    box, clipped, ball = [], [], []
    for w in weights:
        blocks = [w[start:start + TILE] for start in range(0, len(w), TILE)]
        parts = [support(a, bounds, e) for a, bounds, e in zip(blocks, cells, powers, strict=True)]
        box.append(tuple(allowance + sum(q[0][i] for q in parts) for i in (0, 1)))
        clipped.append(tuple(allowance + sum(q[1][i] for q in parts) for i in (0, 1)))
        ball.append(allowance + sum(ceil_root(e * energy(a)) for a, e in zip(blocks, powers, strict=True)))
    return box, clipped, [(bound, bound) for bound in ball]


def fixed_groups(source, codes, exponent):
    """Groups with both signs legal and fixed positive sign counts."""
    groups = []
    for start in range(0, len(source), TILE):
        tile = source[start:start + TILE]
        code = codes[start:start + TILE]
        low, high = min(tile), max(tile)
        step = dyadic_step(max(-low, high), BOOK[-1])
        allowed = ranges(code, step, low, high)
        buckets = defaultdict(list)
        for i, (x, q, (a, b)) in enumerate(zip(tile, code, allowed, strict=True)):
            residual = x - q
            other = q - residual
            if not residual or x in (low, high) or not low <= other <= high:
                continue
            if not bf16_exact(other, exponent) or (not q and (x < 0) != (other < 0)):
                continue
            if not a <= -residual <= b:
                continue
            # The continuous outer interval includes ties. Check the codec on a pair
            # with a peak anchor so the mirrored lane uses the original scale.
            peak = high if high >= -low else low
            if encode_source((peak, other), "E4M3")[1] == q:
                buckets[abs(residual)].append((start + i, residual > 0))
        for magnitude, positions in buckets.items():
            positive = sum(status for _, status in positions)
            if 0 < positive < len(positions):
                groups.append((magnitude, positive, [i for i, _ in positions]))
    return groups


def extrema(source, codes, groups, direction):
    records = []
    for sense in (1, -1):
        x = list(source)
        for magnitude, positive, positions in groups:
            order = sorted(positions, key=lambda i: sense * direction[i], reverse=True)
            for j, i in enumerate(order):
                x[i] = codes[i] + (magnitude if j < positive else -magnitude)
        records.append(x)
    return records


def verify_message(source, alternative, codes, exponent):
    for start in range(0, len(source), TILE):
        old = source[start:start + TILE]
        new = alternative[start:start + TILE]
        q = codes[start:start + TILE]
        assert (min(old), max(old)) == (min(new), max(new))
        assert all(bf16_exact(x, exponent) for x in new)
        assert encode_source(new, "E4M3") == q
        assert all(c or (a < 0) == (b < 0) for a, b, c in zip(old, new, q, strict=True))
        assert sorted(delta(old, q)) == sorted(delta(new, q))
        assert list(map(abs, delta(old, q))) == list(map(abs, delta(new, q)))


def port(weights, source, bias, exponent, width):
    output = [0] * len(weights)
    for start in range(0, len(source), width):
        tile = source[start:start + width]
        partial = [dot(w[start:start + width], tile) for w in weights]
        output = add_round(output, partial, exponent)
    return add_round(output, bias, exponent)


def disjoint(left, right, epsilon, divisor, normalize):
    if not normalize:
        return divisor**2 * energy(delta(left, right)) > (ceil_root(energy(left)) + ceil_root(energy(right)))**2
    l2, r2 = energy(left), energy(right)
    a, b = l2 + epsilon, r2 + epsilon
    # Each normalized reference has norm <= 1. Distance greater than 2/divisor
    # separates even the enlarged equal-radius tolerance balls.
    scale = divisor**2
    threshold = scale * (l2 * b + r2 * a) - 4 * a * b
    cross = dot(left, right)
    return threshold > 0 and (cross <= 0 or threshold**2 > (2 * scale * cross)**2 * a * b)


def receiving_cases(y, reference, intervals, norm_bound, epsilon, rms):
    radial = ceil_root(sum(max(positive, negative)**2 for positive, negative in intervals))
    radial = min(radial, norm_bound)
    result = {}
    for d in DIVISORS:
        if rms:
            result[d] = enough(energy(y), radial, epsilon, d)
        else:
            a = d * d - 1
            separable_risk = sum(max(a * p * p - 2 * v * p, a * n * n + 2 * v * n)
                                 for v, (p, n) in zip(y, intervals, strict=True))
            result[d] = relative_enough(energy(y), radial, d) or separable_risk <= energy(y)
    for error, (positive, negative) in zip(delta(reference, y), intervals, strict=True):
        assert -negative <= error <= positive
    assert energy(delta(reference, y)) <= radial**2
    return dict(radius=radial, admissible=result)


def directions(weights, y, error, intervals, rms):
    axis = max(range(len(weights)), key=lambda i: sum(intervals[i]))
    if rms:
        y2 = energy(y)
        inner = dot(y, error)
        multipliers = [a * y2 - inner * b for a, b in zip(error, y, strict=True)]
    else:
        multipliers = error
    columns = zip(*weights, strict=True)
    return weights[axis], [dot(col, multipliers) for col in columns]


def assess(source, source_exp, weights, coefficients, extents, templates, bias, exponent, epsilon):
    codes = encode_source(source, "E4M3")
    actual = port(weights, source, bias, exponent, TILE // 2)
    low = port(weights, codes, bias, exponent, TILE)
    groups = fixed_groups(source, codes, source_exp)
    cells, powers, limit = [], [], max(map(abs, bias))
    for start, extent in zip(range(0, len(source), TILE), extents, strict=True):
        raw = source[start:start + TILE]
        q = codes[start:start + TILE]
        peak = max(map(abs, raw))
        step = dyadic_step(peak, BOOK[-1])
        cells.append(ranges(q, step, min(raw), max(raw)))
        powers.append(energy(delta(raw, q)))
        limit += extent * max(peak, max(map(abs, q)))
    clearance = port_allowance(limit, 7, exponent) + port_allowance(limit, 4, exponent)
    norms = [ceil_root(len(weights) * clearance**2), ceil_root(2 * len(weights) * clearance**2)]
    spectral = ceil_root(min(ceil_div(bound * sum(v << e for v, e in zip(powers, exponents, strict=True)), scale)
                             for exponents, bound, scale in templates))

    modes = {}
    for rms, matrix, radius in zip((True, False), coefficients, norms, strict=True):
        transform = list if rms else pair
        candidate, reference = transform(low), transform(actual)
        allowance = clearance if rms else 2 * clearance
        spectral_bound = (spectral if rms else ceil_root(2 * spectral**2)) + radius
        box, clipped, ball = image_bounds(matrix, cells, powers, allowance)
        results = {name: receiving_cases(candidate, reference, bounds, spectral_bound, epsilon, rms)
                   for name, bounds in (("energy", ball), ("cell", box), ("both", clipped))}
        predicate = (lambda target, d: passes(target, candidate, epsilon, d)) if rms else (
            lambda target, d: linear_passes(target, candidate, d))
        observed = {d: predicate(reference, d) for d in DIVISORS}
        for outcome in results.values():
            assert all(not certified or observed[d] for d, certified in outcome["admissible"].items())
        searches = []
        for direction in directions(matrix, candidate, delta(reference, candidate), clipped, rms):
            a, b = extrema(source, codes, groups, direction)
            for alternative in (a, b):
                verify_message(source, alternative, codes, source_exp)
            assert dot(direction, b) <= dot(direction, source) <= dot(direction, a)
            x, z = (transform(port(weights, operand, bias, exponent, TILE // 2)) for operand in (a, b))
            for alt in (x, z):
                for error, (p, n) in zip(delta(alt, candidate), clipped, strict=True):
                    assert -n <= error <= p
            searches.append(dict(difference=[i for i, (u, v) in enumerate(zip(a, b, strict=True)) if u != v],
                                 endpoints=[[i for i, (u, v) in enumerate(zip(source, w, strict=True)) if u != v]
                                            for w in (a, b)],
                                 crosses={d: predicate(x, d) != predicate(z, d) for d in DIVISORS},
                                 alternative_fails={d: not (predicate(x, d) and predicate(z, d)) for d in DIVISORS},
                                 disjoint={d: disjoint(x, z, epsilon, d, rms) for d in DIVISORS}))
        modes["rms" if rms else "contrast"] = dict(actual=observed, certificates=results, witnesses=searches,
                                                   error_squared=energy(delta(reference, candidate)),
                                                   spectral_radius=spectral_bound)
    return dict(modes=modes, groups=len(groups), movable_lanes=sum(len(ids) for _, _, ids in groups))


def controls():
    count = 0
    for weights, power, point in product(product(range(-2, 3), repeat=2), range(10), product(range(-2, 3), repeat=2)):
        bounds = [(-2, 1), (-1, 2)]
        if energy(point) <= power and all(a <= v <= b for v, (a, b) in zip(point, bounds, strict=True)):
            score = dot(weights, point)
            _, (positive, negative) = support(weights, bounds, power)
            assert -negative <= score <= positive
            count += 1
    for raw in range(-800, 801):
        peak = 2 * BOOK[-1] + 1
        q = encode_source((peak, raw), "E4M3")[1]
        (a, b), = ranges([q], 4, -peak, peak)
        assert a <= raw - q <= b
        count += 1
    source = [896, -896, 33, 35, 33, 35, 65, 63]
    q = encode_source(source, "E4M3")
    groups = fixed_groups(source, q, -9)
    assert groups and extrema(source, q, groups, list(range(len(source))))[0] != source
    for end in extrema(source, q, groups, list(range(len(source)))):
        verify_message(source, end, q, -9)
    assert disjoint((5, 0), (5, 2), 1, 128, True)
    assert disjoint((5, 0), (5, 2), 1, 128, False)
    assert not disjoint((5, 0), (5, 0), 1, 128, True)
    return count + 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    raw, rows, bias, epsilon, metadata = captured(json.loads(PROTOCOL.read_bytes()), return_source_exponent=True)
    blocks, _, extents, templates = prepare_weights(raw)
    weights = [[v for tile in pieces for v in tile] for pieces in zip(*blocks, strict=True)]
    coefficients = weights, receiver_weights(weights)
    source_exp = metadata["source_exponent"] - 20
    exponent = metadata["common_exponent"] - 40
    bias = [b * FINE**2 for b in bias]
    epsilon *= FINE**4
    records = []
    for position, row in zip(metadata["selected"], rows, strict=True):
        source = [x * FINE for x in row]
        result = assess(source, source_exp, weights, coefficients, extents, templates, bias, exponent, epsilon)
        records.append(dict(row=position, **result))
    assert len(records) == 48
    assert sum(row["modes"]["rms"]["actual"][128] for row in records) == 44
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=checked, source=metadata, records=records),
                                                      allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
