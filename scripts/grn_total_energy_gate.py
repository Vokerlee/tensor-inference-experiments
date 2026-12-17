"""Bound streaming GRN retention given one original full-map energy."""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
import gzip
from itertools import product
import json
from pathlib import Path

from grn_prefix_retention_gate import (
    audit_chunks, audit_final, capture, joint_gap, memory_trace, merge,
    quadratic_max, quadratic_min, zeros,
)
from grn_signed_statistic_update import (
    EPS, SPATIAL, magnitude, mul, norm_lower, norm_upper, outward,
    root, source_data,
)


DIVISORS = (16, 32, 64)
MODES = ("prefix", "one_energy", "one_energy_with_tail")


@dataclass(frozen=True)
class Domain:
    normalized: list[tuple[F, F]]
    mass: F


def max_norm_sum(prefix, total, unit):
    """Maximize sum of channel norms under energy lower bounds and total."""
    remaining = len(prefix)
    fixed = F(0)
    for lower in sorted(prefix, reverse=True):
        if remaining * lower <= total:
            return fixed + root(remaining * total, unit)[1]
        fixed += root(lower, unit)[1]
        total -= lower
        remaining -= 1
    raise AssertionError("the prefix energy must fit the supplied total")


def domain(prefix, total, unit):
    channels = len(prefix)
    remaining = total - sum(prefix)
    assert remaining >= 0
    prefix_roots = [root(slot, unit) for slot in prefix]
    prefix_norm_lo = sum(lo for lo, _ in prefix_roots)
    maximum_sum = max_norm_sum(prefix, total, unit)
    upper_normalizer = EPS + maximum_sum / channels
    bounds = []
    for p, (lo, _hi) in zip(prefix, prefix_roots, strict=True):
        max_i = root(p + remaining, unit)[1]
        other_lo = prefix_norm_lo - lo
        bounds.append(outward((lo / upper_normalizer,
                               channels * max_i / (max_i + other_lo + channels * EPS))))
    mass = outward((0, channels * (1 - EPS / upper_normalizer)))[1]
    return Domain(bounds, mass)


def tail_floor(bounds, scale, bias, rows, energy, unit):
    if not rows:
        assert energy == 0
        return F(0)
    gains = [(min(1 + g * lo, 1 + g * hi), max(1 + g * lo, 1 + g * hi))
             for (lo, hi), g in zip(bounds, scale, strict=True)]
    min_gain = min(max(F(0), a, -b) for a, b in gains)
    max_gain = max(map(magnitude, gains))
    source_lo, source_hi = root(energy, unit)
    offset_energy = rows * sum(v * v for v in bias)
    return max(0, min_gain * source_lo - norm_upper(offset_energy),
               norm_lower(offset_energy) - max_gain * source_hi)**2


def quadratic_domain_upper(quadratics, bounds):
    """Relax box-constrained shared mass with a nonnegative multiplier."""
    extent = bounds.mass - sum(lo for lo, _ in bounds.normalized)
    assert extent >= 0
    pieces = []
    for (a, b, c), (lo, hi) in zip(quadratics, bounds.normalized, strict=True):
        length = min(extent, hi - lo)
        pieces.append((a, 2 * a * lo + b, a * lo**2 + b * lo + c, length))
    slope = max([F(0), *(b + max(0, a * length) for a, b, _, length in pieces)])
    trial = {F(0), slope / 2, slope}
    return min(lam * extent + sum(quadratic_max(a, b - lam, c, length)
                                 for a, b, c, length in pieces) for lam in trial)


def gap(energy, signed, residual, rows, unit, gamma, beta, divisor, bounds):
    quadratics = []
    for s, u, r, g, z in zip(energy, signed, residual, gamma, beta, strict=True):
        weight = (divisor**2 * r - s) * unit**2
        linear = -2 * z * u * unit
        quadratics.append((weight * g**2, (2 * weight + linear) * g,
                           weight + linear - rows * z**2))
    return quadratic_domain_upper(quadratics, bounds)


def replays(chunks, unit, gamma, beta):
    total = sum(sum(c["energy"]) for c in chunks)
    energy, signed = zeros(), zeros()
    states = {(mode, divisor): {"bits": [], "change": zeros(), "residual": zeros()}
              for mode, divisor in product(MODES, DIVISORS)}
    floor_dominates = 0
    for index, chunk in enumerate(chunks, 1):
        energy = merge(energy, chunk["energy"])
        signed = merge(signed, chunk["signed"])
        rows = index * chunk["size"]
        bounds = domain(energy, total, unit)
        tail = tail_floor(bounds.normalized, gamma, beta, SPATIAL - rows,
                          total - sum(energy), unit)
        floor_dominates += tail > 0
        delta, error = chunk["actions"][8]
        prefix_cache, conditional_cache = {}, {}
        for (mode, divisor), state in states.items():
            trial_error = merge(state["residual"], error)
            key = divisor, tuple(trial_error)
            if key not in prefix_cache:
                prefix_cache[key] = joint_gap(energy, signed, trial_error, rows, unit, gamma, beta, divisor)
            answer = prefix_cache[key]
            if answer > 0 and mode != "prefix":
                if key not in conditional_cache:
                    conditional_cache[key] = gap(energy, signed, trial_error, rows, unit, gamma, beta,
                                                 divisor, bounds)
                answer = min(answer, conditional_cache[key] - (tail if mode == "one_energy_with_tail" else 0))
            if answer <= 0:
                state["bits"].append(8)
                state["change"] = merge(state["change"], delta)
                state["residual"] = trial_error
            else:
                state["bits"].append(16)
    return states, floor_dominates


def controls():
    """Check real completions by independent channelwise evaluation."""
    checks = 0
    for original, gamma, beta in (
        ((1, -2, 0), (F(-1, 2), F(1, 3), F(0)), (F(1), F(-1, 2), F(0))),
        ((2, 0, 3), (F(-2), F(-1, 4), F(1)), (F(0), F(1), F(-2))),
    ):
        prefix = [x**2 for x in original]
        for suffix in product(range(-2, 3), repeat=len(prefix)):
            norm_sq = [s + x**2 for s, x in zip(prefix, suffix, strict=True)]
            total = sum(norm_sq)
            bounds = domain(prefix, total, F(1))
            norms = [root(s << 80, F(1, 1 << 40)) for s in norm_sq]
            denominator = tuple(EPS + sum(g) / len(prefix) for g in zip(*norms, strict=True))
            normalized = [(lo / denominator[1], hi / denominator[0]) for lo, hi in norms]
            assert sum(hi for _, hi in normalized) <= bounds.mass
            assert all(lower <= lo <= hi <= upper for (lo, hi), (lower, upper)
                       in zip(normalized, bounds.normalized, strict=True))
            suffix_upper = F(0)
            gap_lower = F(0)
            for x, y, g, b, n in zip(original, suffix, gamma, beta, normalized, strict=True):
                lo, hi = mul((g, g), n)
                lo, hi = 1 + lo, 1 + hi
                suffix_upper += max(abs(y * lo + b), abs(y * hi + b))**2
                gap_lower += quadratic_min(16 - x**2, -2 * b * x, -b**2, (lo, hi))
            assert tail_floor(bounds.normalized, gamma, beta, 1, total - sum(prefix), F(1)) <= suffix_upper
            assert gap(prefix, original, [1] * len(prefix), 1, F(1), gamma, beta, 4, bounds) >= gap_lower
            checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, choices=range(3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    source, unit, _, _, gamma, beta, inputs = source_data(args.block)
    chunks = capture(source, unit)
    checked = audit_chunks(source, chunks)
    total = [sum(v) for v in zip(*(c["energy"] for c in chunks), strict=True)]
    signed = [sum(v) for v in zip(*(c["signed"] for c in chunks), strict=True)]
    assert sum(c["size"] for c in chunks) == SPATIAL
    assert len({c["size"] for c in chunks}) == 1
    states, active_tail = replays(chunks, unit, gamma, beta)
    results = []
    for (mode, divisor), state in states.items():
        audit = audit_final(checked, state, total, signed, state["change"], state["residual"],
                            unit, gamma, beta, divisor, "freeze")
        bits = state["bits"]
        results.append(dict(mode=mode, divisor=divisor, bits=bits, **audit,
                            **memory_trace(chunks, bits),
                            lossless_fallback=memory_trace(chunks, bits, lossless=True)))
    args.output.mkdir(parents=True, exist_ok=True)
    record = dict(block=args.block, inputs=inputs, checks=checks, active_tail=active_tail,
                  total_energy=float(sum(total) * unit**2), results=results)
    (args.output / f"block-{args.block}.json.gz").write_bytes(
        gzip.compress(json.dumps(record, allow_nan=False).encode(), mtime=0))
    print(args.block, len(results), checks, active_tail, flush=True)


if __name__ == "__main__":
    main()
