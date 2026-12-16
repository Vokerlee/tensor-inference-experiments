"""Certify a normalized value readout with exact future attention blocks."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import gzip
import json
from math import isqrt
from pathlib import Path

from attention_value_certificate import PROTOCOL as CAPTURE_PROTOCOL, ROOT, heads


PROTOCOL = ROOT / "data/attention-suffix-certificate-20261216/protocol.json"
POLICIES = ("exact_mass", "split_intervals", "fused_one", "fused_four", "fused_shift",
            "zero_tail", "exact_products")


def total(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def up_root(n):
    x = isqrt(n)
    return x + (x * x != n)


def shift_radius(a, b):
    """Outward upper bound on sqrt(a*b) using binary shifts and addition."""
    if not a or not b:
        return 0
    exponent = ((b - 1).bit_length() - (a - 1).bit_length() + 1) // 2
    if exponent < 0:
        a, b = b, a
        exponent = -exponent
    numerator = (a << (2 * exponent)) + b
    return ((numerator - 1) >> (exponent + 1)) + 1


def nearest(num, den):
    whole, residual = divmod(num, den)
    return whole + (2 * residual > den or (2 * residual == den and whole % 2))


def make_group(p, q, values, start, end, correction):
    n = end-start
    mass = sum(p[start:end])
    e = tuple((q[i]-p[i]) if correction else 0 for i in range(start, end))
    diff = sum(e)
    p2 = sum(v*v for v in p[start:end])
    e2 = sum(v*v for v in e)
    cross = sum(a*b for a, b in zip(p[start:end], e, strict=True))
    vstats = tuple((sum(v), sum(x*x for x in v))
                   for v in zip(*values[start:end], strict=True))
    return n, mass, diff, p2, e2, cross, vstats


def merge(a, b):
    return (*total(a[:6], b[:6]), tuple(total(x, y) for x, y in zip(a[6], b[6], strict=True)))


def keep(groups, group, limit):
    out = (*groups, group)
    if limit and len(out) > limit:
        return (merge(*out[:2]), *out[2:])
    return out


def interval(groups, alpha, beta, shifts=False):
    """Bounds for the projected weights alpha*p + beta*(q-p)."""
    lows = [0]*len(groups[0][6])
    highs = lows.copy()
    for n, mass, diff, p2, e2, cross, values in groups:
        s = alpha*mass+beta*diff
        energy = alpha*alpha*p2+beta*beta*e2+2*alpha*beta*cross
        variance = n*energy-s*s
        assert variance >= 0
        for j, (v, v2) in enumerate(values):
            spread = n * v2 - v * v
            radius = shift_radius(variance, spread) if shifts else up_root(variance * spread)
            lows[j] += (s*v-radius)//n
            highs[j] += -(-(s*v+radius)//n)
    return tuple(zip(lows, highs, strict=True))


def linear(coefficient, lo, hi):
    a, b = coefficient*lo, coefficient*hi
    return min(a, b), max(a, b)


def polynomial(cap, d, e, constant, slope, k):
    return cap, cap*(d+e)-k*slope, cap*d*e-k*constant


def nonnegative(cap, d, e, constant, slope, k, zero_only=False):
    a, b, c = polynomial(cap, d, e, constant, slope, k)
    return c >= 0 and (zero_only or b >= 0 or 4*a*c >= b*b)


def certifies(groups, d, e, value_ranges, cap, k, policy):
    # There must be a defined normalized output even if the remaining
    # mass vanishes. The all-zero leading block is handled separately.
    if not d or (not e and policy != "exact_mass"):
        return d == e == 0
    diff = e-d
    shifts = policy == "fused_shift"
    errors = interval(groups, 0, 1, shifts=shifts)
    if policy == "exact_mass":
        return all(max(abs(a), abs(b))*k <= cap*d for a, b in errors)
    if policy == "split_intervals":
        references = interval(groups, 1, 0)
        const = [total(linear(d, *x), linear(-diff, *y))
                 for x, y in zip(errors, references, strict=True)]
    else:
        const = interval(groups, -diff, d, shifts=shifts)
    for (a, b), (lo, hi), (suffix_lo, suffix_hi) in zip(const, errors, value_ranges, strict=True):
        x, y = linear(-diff, suffix_lo, suffix_hi)
        if not (nonnegative(cap, d, e, b, hi+y, k, policy == "zero_tail") and
                nonnegative(cap, d, e, -a, -lo-x, k, policy == "zero_tail")):
            return False
    return True


def exact_suffix_check(a, b, d, e, bounds, cap, k, fixed_mass):
    if not d or (not e and not fixed_mass):
        return d == e == 0
    if fixed_mass:
        return max(abs(x-y) for x, y in zip(a, b, strict=True))*k <= cap*d
    for x, y, limits in zip(a, b, bounds, strict=True):
        for value in (min(limits), max(limits)):
            for sign in (-1, 1):
                initial = cap * d * e - sign * k * (y * d - x * e)
                derivative = cap * (e + d) - sign * k * (y - x + value * (d - e))
                if initial < 0 or (derivative < 0 and derivative ** 2 > 4 * cap * initial):
                    return False
    return True


def controls():
    # Scaling the prefix keeps its mean at T=0. The differing mass
    # changes the trade-off with a future block of a different mean.
    synthetic = ((1,), (2,), 1, 2, ((-1, 1),), 1, 16, False)
    assert not exact_suffix_check(*synthetic)
    assert nonnegative(1, 1, 2, 0, 2, 16, True)
    assert Fraction(2 + 1, 2 + 1) == Fraction(1 + 1, 1 + 1)
    assert abs(Fraction(2 - 1, 2 + 1) - Fraction(1 - 1, 1 + 1)) == Fraction(1, 3)
    assert exact_suffix_check((0,), (0,), 1, 0, ((-1, 1),), 1, 16, True)
    assert not exact_suffix_check((0,), (0,), 1, 0, ((-1, 1),), 1, 16, False)
    cases, accepted, translated = 0, 0, 0
    for d, e, a, b, bound in product(range(1, 5), range(1, 5), range(-2, 3), range(-2, 3), (2, 8)):
        solved = exact_suffix_check((a,), (b,), d, e, ((-2, 2),), 2, bound, False)
        # Cross-check at the endpoint means and exact stationary points of
        # the denominator-cleared signed slack, with direct rational division.
        masses = {Fraction(t) for t in range(8)}
        for value, sign in product((-2, 2), (-1, 1)):
            shift = sign * bound * (b - a + (d - e) * value) - 2 * (e + d)
            masses.add(max(Fraction(0), Fraction(shift, 4)))
        oracle = all(abs((b + t * u) / (e + t) - (a + t * u) / (d + t)) <= Fraction(2, bound)
                     for t, u in product(masses, range(-2, 3)))
        assert solved == oracle
        assert solved == exact_suffix_check(
            (a + 9 * d,), (b + 9 * e,), d, e, ((7, 11),), 2, bound, False)
        cases += 1
        accepted += solved
    for scale, offset in product((1, 5, 23), (-9, 0, 11)):
        p = [4 * scale, 7 * scale, 11 * scale, 19 * scale]
        q = [2 * scale, 9 * scale, 11 * scale, 13 * scale]
        values = [(x,) for x in (2, 1, -3, 5)]
        shifted = [(x + offset,) for x, in values]
        groups = [make_group(p, q, values, start, start + 2, True) for start in (0, 2)]
        shifted = [make_group(p, q, shifted, start, start + 2, True) for start in (0, 2)]
        d, diff = sum(p), sum(q) - sum(p)
        assert interval(groups, -diff, d) == interval(shifted, -diff, d)
        assert interval([merge(*groups)], -diff, d) == interval([merge(*shifted)], -diff, d)
        translated += 1
    weights = [32, 9, 9, 7, 7]
    ref = [15 * p for p in weights]
    decoded = [32 * nearest(p, 32) for p in ref]
    assert sum(ref) == 960 and sum(decoded) == 928
    good = [(x,) for x in (0, 1, -1, 0, 0)]
    bad = [(x,) for x in (1, 0, 0, -1, 0)]
    assert make_group(ref, decoded, good, 0, 5, True) == make_group(
        ref, decoded, bad, 0, 5, True)
    assert exact_suffix_check(received(ref, good, 0, 5), received(decoded, good, 0, 5),
                              960, 928, ((-1, 1),), 1, 64, False)
    assert not exact_suffix_check(received(ref, bad, 0, 5), received(decoded, bad, 0, 5),
                                  960, 928, ((-1, 1),), 1, 64, False)
    shift_checks = 0
    scales = [*range(33), *(2 ** i + j for i in (20, 33, 75) for j in (-1, 0, 1))]
    for a, b in product(scales, repeat=2):
        radius = shift_radius(a, b)
        assert radius ** 2 >= a * b
        if radius:
            assert 16 * (radius - 1) ** 2 <= 25 * a * b
        shift_checks += 1
    return dict(exact_rational=cases, accepted=accepted, joint_translation=translated,
                indistinguishable_prefixes=2, shift_checks=shift_checks)


def received(weights, values, start, end):
    return tuple(sum(weights[i]*x for i, x in zip(range(start, end), column, strict=True))
                 for column in zip(*values[start:end], strict=True))


def row(p, v, width, bits, k, cfg, value_ranges, cap):
    code_max = (1 << bits)-1
    # Divide a common reference unit by code_max. A tile coefficient
    # uses its own positive maximum; this action is invariant under
    # an exact common rescaling of the incoming softmax weights.
    ref = [x*code_max for x in p]
    decoded = []
    ranges = []
    for start in range(0, len(p), width):
        end = min(start+width, len(p))
        peak = max(p[start:end])
        decoded.extend(nearest(ref[i], peak)*peak if peak else 0 for i in range(start, end))
        ranges.append((start, end))
    tiles = []
    for start, end in ranges:
        totals = [
            make_group(ref, decoded, v, start, end, corrected)
            for corrected in (False, True)
        ]
        ref_side = received(ref, v, start, end)
        low_side = received(decoded, v, start, end)
        tiles.append((totals, ref_side, low_side, start, end))
    result = {}
    for policy in POLICIES:
        groups = ()
        a = b = (0,)*len(v[0])
        d = e = 0
        selected = []
        unsafe_prefixes = 0
        limit = cfg["group_limits"][0 if policy == "fused_one" else 1]
        for (exact, narrow), ref_side, low_side, start, end in tiles:
            a = total(a, ref_side)
            d += exact[1]
            narrow_output = total(b, low_side)
            narrow_mass = e + narrow[1] + narrow[2]
            candidate = keep(groups, narrow, limit)
            if policy == "exact_products":
                good = exact_suffix_check(a, narrow_output, d, narrow_mass,
                                          value_ranges, cap, k, False)
            else:
                good = certifies(candidate, d, narrow_mass, value_ranges, cap, k, policy)
            if good:
                groups = candidate
                b = narrow_output
                e = narrow_mass
                selected.append(end-start)
            else:
                groups = keep(groups, exact, limit)
                b = total(b, ref_side)
                e += exact[1]
                selected.append(0)
            safe = exact_suffix_check(a, b, d, e, value_ranges, cap, k, policy == "exact_mass")
            assert safe or policy == "zero_tail"
            unsafe_prefixes += not safe
        normalization = d if policy == "exact_mass" else e
        assert normalization > 0 and d == sum(ref)
        max_error = max(abs(d*y-normalization*x) for x, y in zip(a,b, strict=True))
        passes = max_error*k <= cap*d*normalization
        if policy != "zero_tail":
            assert passes
        result[policy] = dict(narrow_keys=sum(selected), narrow_tiles=sum(v > 0 for v in selected),
                              unsafe_prefixes=unsafe_prefixes, passed=passes,
                              max_error=[max_error, cap*d*normalization])
    return result


def run(cfg):
    source = json.loads(CAPTURE_PROTOCOL.read_bytes())
    counts = {}
    records = []
    for key, p, v, _, _ in heads(source):
        value_ranges = tuple((min(col), max(col)) for col in zip(*v, strict=True))
        cap = max(max(abs(lo), abs(hi)) for lo, hi in value_ranges)
        assert cap > 0
        for index, probabilities in enumerate(p):
            for width, bits, k in product(cfg["key_tiles"], cfg["probability_bits"],
                                          cfg["tolerance_denominators"]):
                result = row(probabilities, v, width, bits, k, cfg, value_ranges, cap)
                records.append(dict(head=key, row=index, tile=width, bits=bits, tolerance=k, results=result))
                for policy, item in result.items():
                    label = f"{width}/{bits}/{k}/{policy}"
                    cnt = counts.setdefault(label, Counter())
                    cnt["rows"] += 1
                    cnt["passes"] += item["passed"]
                    cnt["unsafe_prefixes"] += item["unsafe_prefixes"]
                    cnt["all_narrow"] += item["narrow_keys"] == len(probabilities)
                    cnt["narrow_keys"] += item["narrow_keys"]
                    cnt["keys"] += len(probabilities)
    return dict(counts=counts, controls=controls(), records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    cfg = json.loads(PROTOCOL.read_bytes())
    result = run(cfg)
    target.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    (target/"cases.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps(dict(rows=len(result["records"]), controls=result["controls"])), flush=True)


if __name__ == "__main__":
    main()
