"""Compare wide reruns against low-pass reuse with certified residual issues."""

import argparse
from bisect import bisect_left
import gzip
from itertools import product
import json
from math import isqrt
from pathlib import Path

from audit_causal_affine_exclusion import BOOKS, FINE, TILE, ceil_div, ceil_root, dot, dyadic_step, encode_source, energy, rn32
from learned_column_observer_inputs import PROTOCOL, captured
from whole_receiver_bounds import gram, limits


DIVISORS = (32, 64, 128, 256)
MODES = ("E4M3", "E2M1")
N = 128


def block_quantize(values):
    # E4M3 units are multiples of 2^-9 of the shared scale.
    book = BOOKS["E4M3"]
    step = dyadic_step(max(map(abs, values)), book[-1])
    result = []
    for value in values:
        high = bisect_left(book, ceil_div(abs(value), step))
        low = max(0, high-1)
        index = min((low, high), key=lambda k: (abs(step*book[k]-abs(value)), k % 2))
        result.append(step*book[index]*(-1 if value < 0 else 1))
    return result


def bf16_exact(value, exponent):
    magnitude = abs(value)
    if not magnitude:
        return True
    trailing = (magnitude & -magnitude).bit_length()-1
    return (exponent+trailing >= -133 and magnitude.bit_length()-trailing <= 8
            and magnitude.bit_length()+exponent <= 128)


def prepare_weights(matrix):
    count = len(matrix[0]) // TILE
    blocks, spectral, extents = [], [], []
    for i in range(count):
        tile = [row[i*TILE:(i+1)*TILE] for row in matrix]
        flat = [value*FINE for row in tile for value in row]
        quantized = block_quantize(flat)
        ready = [quantized[j:j+TILE] for j in range(0, len(quantized), TILE)]
        blocks.append(ready)
        spectral.append(limits(gram(list(zip(*ready, strict=True))))[1])
        extents.append(max(sum(map(abs, row)) for row in ready))
    return blocks, spectral, extents


def delta(left, right):
    return [a-b for a, b in zip(left, right, strict=True)]


def projection(block, row):
    return [dot(weights, row) for weights in block]


def add_round(acc, value, exponent):
    return [rn32(a+b, exponent) for a, b in zip(acc, value, strict=True)]


def passes(reference, received, regularizer, divisor):
    r = energy(reference)
    s = energy(received)
    a, b = r+regularizer, s+regularizer
    d = divisor**2
    left = (d-1)*r*b+d*s*a
    cross = dot(reference, received)
    return cross >= 0 and left**2 <= (2*d*cross)**2*a*b


def enough(squared_length, radius, regularizer, divisor):
    """Sufficient visible RMS test from a ball about the materialized output."""
    lower = max(0, isqrt(squared_length)-radius)**2
    top = lower
    bottom = 2*divisor**2*(lower+regularizer)
    return bool(lower and radius**2*bottom**2 <= (squared_length+regularizer)*top*(2*bottom-top))


def port_allowance(peak, rounds, exponent):
    radius = 0
    for _ in range(rounds):
        assert (peak+radius).bit_length()+exponent <= 127
        radius += ceil_div(peak+radius, 1 << 24) + max(1, 1 << max(0, -149-exponent))
    return radius


def controls():
    cases = 0
    for center, error, eta, d in product((1, 16, 200), (0, 1, 4), (1, 8), (2, 8, 32)):
        if enough(center**2, error, eta, d):
            for dx, dy in product(range(-error, error+1), repeat=2):
                if dx*dx+dy*dy <= error*error:
                    assert passes((center+dx, dy), (center, 0), eta, d)
                    cases += 1
    return cases


class RowRun:
    def __init__(self, blocks, spectral, extents, bias, row, mode, exponent):
        self.exp, self.bias = exponent, bias
        high = [row[i:i+TILE] for i in range(0, len(row), TILE)]
        low = [encode_source(t, mode) for t in high]
        residual = [delta(x, q) for x, q in zip(high, low, strict=True)]
        corrections = [encode_source(t, "E4M3") for t in residual]
        self.raw = [ceil_root(u*energy(t)) for u, t in zip(spectral,residual, strict=True)]
        self.refined = [ceil_root(u*energy(delta(t, e))) for u,t,e in zip(spectral,residual,corrections,strict=True)]
        self.shift = [ceil_root(u*energy(e)) for u,e in zip(spectral, corrections, strict=True)]
        self.order = sorted((i for i in range(len(high)) if self.refined[i] < self.raw[i]),
                            key=lambda i: self.raw[i]-self.refined[i], reverse=True)
        widest = sum(cap*(max(max(map(abs, a)), max(map(abs,b)))+max(map(abs,c)))
                     for cap,a,b,c in zip(extents,high,low,corrections,strict=True))+max(map(abs,bias))
        self.radial_port = ceil_root(N)*port_allowance(widest, 7, exponent)
        self.low = [projection(w, q) for w,q in zip(blocks,low,strict=True)]
        self.residual = [projection(w, e) for w,e in zip(blocks,corrections,strict=True)]
        wide = [projection([w[s:s+TILE//2] for w in block], a[s:s+TILE//2])
                for block,a in zip(blocks,high,strict=True) for s in (0,TILE//2)]
        self.ref = self.result(wide)
        self.outputs = {mask: self.result(self.low+[self.residual[i] for i in self.order if mask & (1<<i)])
                        for mask in range(1<<len(high)) if all(not mask & (1<<i) or i in self.order for i in range(len(high)))}
        self.radii = {mask: sum(self.refined[i] if mask & (1<<i) else self.raw[i] for i in range(len(high)))+2*self.radial_port
                      for mask in self.outputs}
        assert all(energy(delta(x,self.ref)) <= self.radii[m]**2 for m,x in self.outputs.items())

    def result(self, partials):
        accum = [0]*N
        for tile in partials:
            accum = add_round(accum, tile, self.exp)
        return add_round(accum, self.bias, self.exp)

    def upper_output_norm(self, mask):
        rest = sum(self.shift[i] for i in self.order if not mask & (1<<i))
        return ceil_root(energy(self.outputs[mask]))+rest+2*self.radial_port

    def evaluate(self, epsilon, divisor):
        actual = {mask: passes(self.ref,x,epsilon,divisor) for mask,x in self.outputs.items()}
        certified = {mask: enough(energy(x),self.radii[mask],epsilon,divisor) for mask,x in self.outputs.items()}
        assert all(not ok or actual[m] for m,ok in certified.items())
        best = min((m.bit_count()+3 for m in actual if actual[m]), default=6)
        best_mask = min((m for m in actual if actual[m]), key=int.bit_count, default=None)
        result = dict(actual=actual[0], safe=certified[0], oracle_issues=best, actual_masks=[m for m in actual if actual[m]],
                      best_mask=best_mask)
        for shortcut in (False,True):
            mask = 0
            terminal = sum(1 << i for i in self.order)
            for count in range(len(self.order)+1):
                if certified[mask]:
                    break
                if shortcut and not enough(self.upper_output_norm(mask)**2,self.radii[terminal],epsilon,divisor):
                    assert not any(ok for m,ok in certified.items() if m & mask == mask)
                    break
                if count < len(self.order):
                    mask |= 1 << self.order[count]
            result["shortcut" if shortcut else "reuse"] = dict(
                issues=3+mask.bit_count()+(0 if certified[mask] else 6), used_mask=mask,
                accepted=certified[mask], checks=1+mask.bit_count())
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(PROTOCOL.read_bytes())
    weights, rows, bias, epsilon, source = captured(spec, return_source_exponent=True)
    ready, spectral, extents = prepare_weights(weights)
    exponent = source["common_exponent"]-40
    assert all(bf16_exact(w, exponent-source["source_exponent"]+20) for block in ready for row in block for w in row)
    bias = [b*FINE**2 for b in bias]
    epsilon *= FINE**4
    checks = controls()
    records = []
    for position,row in zip(source["selected"], rows, strict=True):
        for mode in MODES:
            replay = RowRun(ready,spectral,extents,bias,[x*FINE for x in row],mode,exponent)
            records.append(dict(row=position,mode=mode,results={str(d):replay.evaluate(epsilon,d) for d in DIVISORS}))
    assert len(records) == 96
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=checks, source=source, records=records),
                                                      allow_nan=False).encode(),mtime=0))


if __name__ == "__main__":
    main()
