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
    blocks, gram_blocks, extents = [], [], []
    for i in range(count):
        tile = [row[i*TILE:(i+1)*TILE] for row in matrix]
        flat = [value*FINE for row in tile for value in row]
        quantized = block_quantize(flat)
        ready = [quantized[j:j+TILE] for j in range(0, len(quantized), TILE)]
        blocks.append(ready)
        gram_blocks.append(gram(list(zip(*ready, strict=True))))
        extents.append(max(sum(map(abs, row)) for row in ready))
    spectral = [limits(g)[1] for g in gram_blocks]
    templates = []
    for exponents in product(range(4), repeat=count):
        if min(exponents) != 0:
            continue
        stretch = max(exponents)
        scaled = [[sum(g[i][j] << (stretch-e) for g,e in zip(gram_blocks,exponents,strict=True))
                   for j in range(N)] for i in range(N)]
        templates.append((exponents, limits(scaled)[1], 1 << stretch))
    return blocks, spectral, extents, templates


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
    def __init__(self, blocks, spectral, extents, templates, bias, row, mode, exponent):
        self.exp, self.bias = exponent, bias
        high = [row[i:i+TILE] for i in range(0, len(row), TILE)]
        low = [encode_source(t, mode) for t in high]
        residual = [delta(x, q) for x, q in zip(high, low, strict=True)]
        corrections = [encode_source(t, "E4M3") for t in residual]
        raw_energy = list(map(energy,residual))
        refined_energy = [energy(delta(t,e)) for t,e in zip(residual,corrections,strict=True)]
        self.raw = [ceil_root(u*e) for u, e in zip(spectral,raw_energy, strict=True)]
        self.refined = [ceil_root(u*e) for u,e in zip(spectral,refined_energy,strict=True)]
        coarse_energy = []
        for error, power in zip(residual,raw_energy,strict=True):
            book = BOOKS["E4M3"]
            step = dyadic_step(max(map(abs,error)),book[-1])
            twice_gap = step*max(b-a for a,b in zip(book,book[1:]))
            coarse_energy.append(min(power,ceil_div(len(error)*twice_gap**2,4)))
        assert all(e <= c for e,c in zip(refined_energy,coarse_energy,strict=True))
        self.stats_only = sorted((i for i in range(len(high)) if coarse_energy[i] < raw_energy[i]),
                                 key=lambda i: spectral[i]*(raw_energy[i]-coarse_energy[i]), reverse=True)
        self.stats_suffix_floor = set(self.stats_only)
        self.shift = [ceil_root(u*energy(e)) for u,e in zip(spectral, corrections, strict=True)]
        self.shift_from_stats = [ceil_root(a*b)+ceil_root(a*c) for a,b,c in
                                 zip(spectral,raw_energy,coarse_energy,strict=True)]
        self.order = sorted((i for i in range(len(high)) if refined_energy[i] < raw_energy[i]),
                            key=lambda i: self.raw[i]-self.refined[i], reverse=True)
        widest = sum(cap*(max(max(map(abs, a)), max(map(abs,b)))+2*max(map(abs,c)))
                     for cap,a,b,c in zip(extents,high,low,residual,strict=True))+max(map(abs,bias))
        self.radial_port = ceil_root(N)*port_allowance(widest, 7, exponent)
        self.low = [projection(w, q) for w,q in zip(blocks,low,strict=True)]
        self.residual = [projection(w, e) for w,e in zip(blocks,corrections,strict=True)]
        wide = [projection([w[s:s+TILE//2] for w in block], a[s:s+TILE//2])
                for block,a in zip(blocks,high,strict=True) for s in (0,TILE//2)]
        self.ref = self.result(wide)
        self.outputs = {mask: self.result(self.low+[self.residual[i] for i in self.order if mask & (1<<i)])
                        for mask in range(1<<len(high)) if all(not mask & (1<<i) or i in self.order for i in range(len(high)))}
        self.radii = {}
        self.weighted_radii = {}
        self.stats_floor = {}
        for mask in self.outputs:
            powers = [refined_energy[i] if mask & (1<<i) else raw_energy[i] for i in range(len(high))]
            self.radii[mask] = sum(self.refined[i] if mask & (1<<i) else self.raw[i] for i in range(len(high)))+2*self.radial_port
            self.weighted_radii[mask] = min(self.radii[mask], self.bank_radius(powers,templates)+2*self.radial_port)
            lower_powers = [powers[i] if mask & (1<<i) or i not in self.stats_suffix_floor else 0 for i in range(len(high))]
            lower_triangle = sum(ceil_root(e*u) for e,u in zip(lower_powers,spectral,strict=True))
            self.stats_floor[mask] = min(lower_triangle,self.bank_radius(lower_powers,templates))+2*self.radial_port
        assert all(energy(delta(x,self.ref)) <= self.weighted_radii[m]**2 for m,x in self.outputs.items())

    @staticmethod
    def bank_radius(energies, templates):
        return ceil_root(min(ceil_div(bound*sum(v << e for v,e in zip(energies, exponents, strict=True)), scale)
                             for exponents,bound,scale in templates))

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
        measured = ceil_root(energy(delta(self.outputs[0],self.ref)))
        limit = energy(self.outputs[0])
        result["oracle_radius_low"] = enough(limit,measured,epsilon,divisor)
        result["low_squared_bound_ratio"] = self.weighted_radii[0]**2 / max(1,measured**2)
        result["fixed_certified_masks"] = [m for m,out in self.outputs.items()
                                           if enough(energy(out),self.weighted_radii[m],epsilon,divisor)]
        assert all(actual[m] for m in result["fixed_certified_masks"])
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
        result["bank_low"] = enough(energy(self.outputs[0]),self.weighted_radii[0],epsilon,divisor)
        assert not result["bank_low"] or actual[0]
        mask, acc = 0, [0]*N
        for partial in self.low:
            acc = add_round(acc,partial,self.exp)
        for count in range(len(self.stats_only)+1):
            out = add_round(acc,self.bias,self.exp)
            assert energy(delta(out,self.ref)) <= self.weighted_radii[mask]**2
            accepted = enough(energy(out),self.weighted_radii[mask],epsilon,divisor)
            if accepted:
                assert passes(self.ref,out,epsilon,divisor)
                break
            rest = sum(self.shift_from_stats[i] for i in self.stats_only if not mask & (1<<i))
            ceiling = ceil_root(energy(out))+rest+2*self.radial_port
            if not enough(ceiling**2,self.stats_floor[mask],epsilon,divisor):
                break
            if count < len(self.stats_only):
                i = self.stats_only[count]
                assert i in self.order
                acc = add_round(acc,self.residual[i],self.exp)
                mask |= 1 << i
        result["stats_only"] = dict(issues=3+mask.bit_count()+(0 if accepted else 6), used_mask=mask,
                                    accepted=accepted, checks=1+mask.bit_count())
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(PROTOCOL.read_bytes())
    weights, rows, bias, epsilon, source = captured(spec, return_source_exponent=True)
    ready, spectral, extents, templates = prepare_weights(weights)
    exponent = source["common_exponent"]-40
    assert all(bf16_exact(w, exponent-source["source_exponent"]+20) for block in ready for row in block for w in row)
    bias = [b*FINE**2 for b in bias]
    epsilon *= FINE**4
    checks = controls()
    records = []
    for position,row in zip(source["selected"], rows, strict=True):
        for mode in MODES:
            replay = RowRun(ready,spectral,extents,templates,bias,[x*FINE for x in row],mode,exponent)
            records.append(dict(row=position,mode=mode,results={str(d):replay.evaluate(epsilon,d) for d in DIVISORS}))
    assert len(records) == 96
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(dict(controls=checks, source=source, records=records),
                                                      allow_nan=False).encode(),mtime=0))


if __name__ == "__main__":
    main()
