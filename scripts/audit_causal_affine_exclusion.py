"""Certify that a precision choice cannot be repaired by an affine panel update."""

import argparse
from bisect import bisect_left
from fractions import Fraction
import gzip
from itertools import chain, product
import json
from math import isqrt
from pathlib import Path

from learned_column_observer_inputs import PROTOCOL, captured
from whole_receiver_bounds import gram, limits


RANKS = (4, 8, 16, 32)
DIVISORS = (8, 16, 32, 64, 128)
N = 128
TILE = 256
GROUP = 32
FINE = 1 << 20
BOOKS = {
    "INT4": tuple(range(8)),
    "E2M1": (0, 1, 2, 3, 4, 6, 8, 12),
    "E4M3": tuple(chain(range(8), ((8 + (i & 7)) << ((i >> 3) - 1) for i in range(8, 127)))),
}


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def energy(values):
    return sum(v * v for v in values)


def ceil_div(numerator, denominator):
    return -(-numerator // denominator)


def ceil_root(value):
    floor = isqrt(value)
    return floor + (floor * floor < value)


def nearest(value, divisor):
    quotient, remainder = divmod(abs(value), divisor)
    bump = 2 * remainder > divisor or (2 * remainder == divisor and quotient % 2)
    return (-1 if value < 0 else 1) * (quotient + bump)


def dyadic_step(peak, cap):
    return 1 << max(0, (max(0, ceil_div(peak, cap) - 1)).bit_length())


def encode_source(source, mode):
    book = BOOKS[mode]
    decoded = []
    for start in range(0, len(source), TILE):
        tile = source[start:start+TILE]
        step = dyadic_step(max(map(abs, tile)), book[-1])
        assert step * book[-1] >= max(map(abs, tile))
        for value in tile:
            peak = abs(value)
            high = bisect_left(book, ceil_div(peak, step))
            low = max(0, high-1)
            code = min((low, high), key=lambda i: (abs(step*book[i]-peak), i % 2))
            decoded.append((-1 if value < 0 else 1) * book[code] * step)
    return decoded


def rn32(value, exponent):
    shift = max(0, abs(value).bit_length()-24, -149-exponent)
    result = nearest(value, 1 << shift) << shift
    assert not result or abs(result).bit_length()+exponent <= 128
    return result


def decoded_port(weights, row, bias, exponent):
    result = []
    for w, b in zip(weights, bias, strict=True):
        total = 0
        for start in range(0, len(row), TILE):
            total = rn32(total + dot(w[start:start+TILE], row[start:start+TILE]), exponent)
        result.append(rn32(total+b, exponent))
    return result


def walsh(code):
    return tuple((-1 if (code & j).bit_count() % 2 else 1) for j in range(N))


def cone_distance_raw(x, y, error_x, error_y):
    """Return a nonnegative rational lower distance in unnormalized probe units."""
    b = energy(y)
    if b == error_y == 0:
        return Fraction(max(0, isqrt(energy(x))-error_x))
    if b <= error_y**2:
        return Fraction(0)
    h = abs(dot(x, y))
    exterior = energy(x)*b-h*h
    lower = isqrt(exterior*(b-error_y**2))-h*error_y-error_x*b
    return Fraction(max(0, lower), b)


class Descriptors:
    def __init__(self, weights, bias):
        self.bias_squared = energy(bias)
        self.spectral = limits(gram(list(zip(*weights, strict=True))))[1]
        self.tile_mass = [max(sum(map(abs, w[i:i+TILE])) for w in weights)
                          for i in range(0, len(weights[0]), TILE)]
        self.bias_peak = max(map(abs, bias))
        grouped = [[sum(w[i:i+GROUP]) for i in range(0, len(w), GROUP)] for w in weights]
        residual = [[GROUP*x - group[i//GROUP] for i, x in enumerate(w)]
                    for w, group in zip(weights, grouped, strict=True)]
        self.tail_spectral = limits(gram(list(zip(*residual, strict=True))))[1]
        columns = list(zip(*grouped, strict=True)) + [[b*GROUP for b in bias]]
        self.center_gram = gram(list(zip(*columns, strict=True)))
        self.signs = [walsh(i) for i in range(1, RANKS[-1]+1)]
        self.offset = [dot(v, bias) for v in self.signs]
        wcols = list(zip(*weights, strict=True))
        self.exact = [[dot(v, col) for col in wcols] for v in self.signs]
        self.narrow, self.narrow_residual = [], []
        for row in self.exact:
            step = dyadic_step(max(map(abs, row)), 32767)
            decoded = [nearest(x, step)*step for x in row]
            assert max(abs(x)//step for x in decoded) <= 32767
            self.narrow.append(decoded)
            self.narrow_residual.append(energy(a-b for a, b in zip(row, decoded, strict=True)))

    def norm_bounds(self, row):
        raw = energy(row)
        global_bound = ceil_root(self.spectral*raw) + ceil_root(self.bias_squared)
        means = [sum(row[i:i+GROUP]) for i in range(0, len(row), GROUP)]
        augmented = means + [1]
        center = dot(augmented, [dot(augmented, g) for g in self.center_gram])
        tail_energy = GROUP*raw-energy(means)
        tail = ceil_root(ceil_div(tail_energy*self.tail_spectral, GROUP))
        return global_bound, min(global_bound, ceil_div(ceil_root(center)+tail, GROUP))

    def port_radius(self, row, exponent):
        tile_peaks = [max(map(abs, row[i:i+TILE])) for i in range(0, len(row), TILE)]
        max_magnitude = dot(tile_peaks, self.tile_mass)+self.bias_peak
        error = 0
        for _ in range(len(tile_peaks)+1):
            peak = max_magnitude+error
            assert peak.bit_length()+exponent <= 127
            error += ceil_div(peak, 1 << 24) + max(1, 1 << max(0, -149-exponent))
        return error

    def probes(self, row, source_energy, rank, packed):
        coefficients = self.narrow if packed else self.exact
        values = [dot(w, row)+b for w, b in zip(coefficients[:rank], self.offset[:rank], strict=True)]
        radius = ceil_root(sum(ceil_root(e * source_energy)**2 for e in self.narrow_residual[:rank])) if packed else 0
        return values, radius


def repair_floor(reference, candidate):
    mx = Fraction(sum(reference), N)
    my = Fraction(sum(candidate), N)
    vx = [x-mx for x in reference]
    vy = [y-my for y in candidate]
    y_norm = energy(vy)
    residual = energy(vx) - (dot(vx, vy)**2/y_norm if y_norm else 0)
    return residual / energy(reference)


def inspect(source, matrix, bias, exponent, descriptors):
    reference = [dot(w, source)+b for w, b in zip(matrix, bias, strict=True)]
    global_upper, centered_upper = descriptors.norm_bounds(source)
    true_norm = energy(reference)
    assert true_norm <= centered_upper**2 <= global_upper**2
    outcomes = {}
    for mode in BOOKS:
        row = encode_source(source, mode)
        port = decoded_port(matrix, row, bias, exponent)
        exact = [dot(w, row)+b for w, b in zip(matrix, bias, strict=True)]
        port_radius = descriptors.port_radius(row, exponent)
        assert all(abs(a-b) <= port_radius for a, b in zip(port, exact, strict=True))
        optimum = repair_floor(reference, port)
        cases = {}
        for rank, packed, use_port in product(RANKS, (False, True), (False, True)):
            x, x_radius = descriptors.probes(source, energy(source), rank, packed)
            y, y_radius = descriptors.probes(row, energy(row), rank, packed)
            actual_x = [dot(q, reference) for q in descriptors.signs[:rank]]
            actual_y = [dot(q, port if use_port else exact) for q in descriptors.signs[:rank]]
            assert energy(a-b for a, b in zip(actual_x, x, strict=True)) <= x_radius**2
            y_radius += N*port_radius if use_port else 0
            assert energy(a-b for a, b in zip(actual_y, y, strict=True)) <= y_radius**2
            bound = cone_distance_raw(x, y, x_radius, y_radius)**2 / N
            actual = optimum if use_port else repair_floor(reference, exact)
            assert bound <= actual * true_norm
            cases[f"{rank}/{'int16' if packed else 'exact'}/{'port' if use_port else 'ideal'}"] = {
                "certificate": {name: [d for d in DIVISORS if d*d*bound > upper] for name, upper in
                                (("global", global_upper**2), ("centered", centered_upper**2), ("oracle", true_norm))},
                "relative_lower_squared": float(bound/centered_upper**2),
            }
        outcomes[mode] = dict(realized_floor_squared=float(optimum), cases=cases)
    return dict(bound_ratio=float(Fraction(centered_upper**2, true_norm)),
                global_ratio=float(Fraction(global_upper**2, true_norm)), modes=outcomes)


def controls():
    control = (4, 0), (0, 3)
    assert cone_distance_raw(*control, 0, 0) == 4
    assert cone_distance_raw(*control, 1, 0) == 3
    assert cone_distance_raw(*control, 0, 3) == 0
    assert cone_distance_raw(*control, 0, 1) == Fraction(33, 9)
    assert rn32(2**24+1, 0) == 2**24
    assert rn32(2**24+3, 0) == 2**24+4
    return 6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(PROTOCOL.read_bytes())
    weights, rows, bias, _, info = captured(spec)
    exponent = info["common_exponent"]-20
    bias = [b*FINE for b in bias]
    descriptors = Descriptors(weights, bias)
    checks = controls()
    data = []
    for position, row in zip(info["selected"], rows, strict=True):
        record = inspect([v*FINE for v in row], weights, bias, exponent, descriptors)
        data.append(dict(position=position, **record))
    result = dict(controls=checks, source=info, rows=data)
    assert len(data) == 48
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
