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
MODES = ("prefix", "one_energy", "one_energy_with_tail", "exponent_energy", "three_bit_energy")
SMALL_SQUARES = (0, 1, 4, 9, 16, 25, 36, 49)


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


def coarse_energy(source, bits):
    """One dyadic energy summary using exponents and at most three leading bits."""
    lower = 0
    for x in source:
        value = abs(x)
        shift = max(0, value.bit_length() - bits)
        lower += SMALL_SQUARES[value >> shift] << (2 * shift)
    smallest = 1 << (bits - 1)
    upper = lower * (smallest + 1)**2 // smallest**2
    return lower, upper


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


def tail_floor(bounds, scale, bias, rows, low_energy, high_energy, unit):
    if not rows:
        assert low_energy == high_energy == 0
        return F(0)
    gains = [(min(1 + g * lo, 1 + g * hi), max(1 + g * lo, 1 + g * hi))
             for (lo, hi), g in zip(bounds, scale, strict=True)]
    min_gain = min(max(F(0), a, -b) for a, b in gains)
    max_gain = max(map(magnitude, gains))
    source_lo = root(low_energy, unit)[0]
    source_hi = root(high_energy, unit)[1]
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


def replays(chunks, unit, gamma, beta, observations):
    energy, signed = zeros(), zeros()
    states = {(mode, divisor): {"bits": [], "change": zeros(), "residual": zeros()}
              for mode, divisor in product(MODES, DIVISORS)}
    active_tail = dict.fromkeys(observations, 0)
    rows = 0
    for chunk in chunks:
        energy = merge(energy, chunk["energy"])
        signed = merge(signed, chunk["signed"])
        rows += chunk["size"]
        prefix_energy = sum(energy)
        unseen = SPATIAL - rows
        domains, tails = {}, {}
        for mode, (minimum, maximum) in observations.items():
            low, high = (max(0, minimum - prefix_energy), maximum - prefix_energy) if unseen else (0, 0)
            bounds = domain(energy, prefix_energy + high, unit)
            tail = tail_floor(bounds.normalized, gamma, beta, unseen, low, high, unit)
            domains[mode], tails[mode] = bounds, tail
            active_tail[mode] += tail > 0
        delta, error = chunk["actions"][8]
        prefix_cache, conditional_cache = {}, {}
        for (mode, divisor), state in states.items():
            trial_error = merge(state["residual"], error)
            key = divisor, tuple(trial_error)
            if key not in prefix_cache:
                prefix_cache[key] = joint_gap(energy, signed, trial_error, rows, unit, gamma, beta, divisor)
            answer = prefix_cache[key]
            if answer > 0 and mode != "prefix":
                observation = "one_energy_with_tail" if mode == "one_energy" else mode
                conditional = observation, key
                if conditional not in conditional_cache:
                    conditional_cache[conditional] = gap(energy, signed, trial_error, rows, unit,
                                                         gamma, beta, divisor, domains[observation])
                tail = 0 if mode == "one_energy" else tails[mode]
                answer = min(answer, conditional_cache[conditional] - tail)
            if answer <= 0:
                state["bits"].append(8)
                state["change"] = merge(state["change"], delta)
                state["residual"] = trial_error
            else:
                state["bits"].append(16)
    return states, active_tail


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
            tail_energy = total - sum(prefix)
            assert tail_floor(bounds.normalized, gamma, beta, 1, tail_energy, tail_energy, F(1)) <= suffix_upper
            for bits in (1, 3):
                lower, upper = coarse_energy(original + suffix, bits)
                assert lower <= total <= upper
                domain_with_interval = domain(prefix, upper, F(1))
                assert sum(hi for _, hi in normalized) <= domain_with_interval.mass
                assert all(a <= lo <= hi <= b for (lo, hi), (a, b)
                           in zip(normalized, domain_with_interval.normalized, strict=True))
                lower_tail, upper_tail = max(0, lower - sum(prefix)), upper - sum(prefix)
                assert tail_floor(domain_with_interval.normalized, gamma, beta, 1,
                                  lower_tail, upper_tail, F(1)) <= suffix_upper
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
    energy = sum(total)
    observations = dict(one_energy_with_tail=(energy, energy),
                        exponent_energy=coarse_energy(source, 1),
                        three_bit_energy=coarse_energy(source, 3))
    assert all(lo <= energy <= hi for lo, hi in observations.values())
    states, active_tail = replays(chunks, unit, gamma, beta, observations)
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
                  total_energy=float(energy * unit**2), energy_units=energy,
                  unit_power=unit.numerator.bit_length() - unit.denominator.bit_length(),
                  observations=observations, results=results)
    (args.output / f"block-{args.block}.json.gz").write_bytes(
        gzip.compress(json.dumps(record, allow_nan=False).encode(), mtime=0))
    print(args.block, len(results), checks, active_tail, flush=True)


if __name__ == "__main__":
    main()
