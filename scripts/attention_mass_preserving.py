"""Compare finite-scale and one-key compensation of tiled attention masses."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from itertools import product
import json
from math import gcd
from pathlib import Path

from attention_suffix_certificate import (
    CAPTURE_PROTOCOL, ROOT, certifies, exact_suffix_check, heads, interval, keep, make_group,
    nearest, received, total,
)


PROTOCOL = ROOT / "data/attention-mass-preserving-20261216/protocol.json"


def covering_step(peak, cap):
    needed = max(1, (peak + cap - 1) // cap)
    return 1 << (needed - 1).bit_length()


def prefix_codes(p, step, cap):
    codes = []
    mass = previous = 0
    for value in p:
        mass += value
        cumulative = (2 * mass + step) // (2 * step)
        code = cumulative - previous
        assert 0 <= code <= cap
        codes.append(code)
        previous = cumulative
    assert 2 * abs(mass - previous * step) <= step
    return codes


def odd(integer):
    integer = abs(integer)
    return integer // (integer & -integer) if integer else 0


def significand(integer):
    return odd(integer).bit_length()


def dyadic_ratio_bits(mass, code_mass):
    """Return exact significand width, or None for a non-dyadic ratio."""
    common = gcd(mass, code_mass)
    if odd(code_mass // common) != 1:
        return None
    return significand(mass // common)


def round_ratio(num, den, bits):
    """Return a nearest-even scale on the supplied padded integer lattice."""
    shift = max(0, (num // den).bit_length() - bits)
    quotient = nearest(num, den << shift)
    return quotient << shift


def round_signed(integer, bits):
    rounded = round_ratio(abs(integer), 1, bits)
    return rounded if integer >= 0 else -rounded


def shift_group(group, p_value, old_error, delta):
    n, mass, diff, p2, e2, cross, values = group
    return (n, mass, diff + delta, p2, e2 + 2 * delta * old_error + delta * delta,
            cross + delta * p_value, values)


def corrected(prefix, anchor, delta):
    output = list(prefix)
    output[anchor] += delta
    assert output[anchor] >= 0
    return output


def prepare(p, values, cap, spec):
    peak = max(p)
    anchor = p.index(peak)
    step = covering_step(peak, cap)
    rounded = [nearest(x, step) * step for x in p]
    codes = prefix_codes(p, step, cap)
    code_mass = sum(codes)
    mass = sum(p)
    prefix = [c * step for c in codes]
    deficit = mass - code_mass * step
    assert not mass or code_mass
    anchor_bits = significand(deficit)
    scale_bits = dyadic_ratio_bits(mass, code_mass) if mass else 0
    wide = make_group(p, p, values, 0, len(p), False)
    original = received(p, values, 0, len(p))
    prefix_group = make_group(p, prefix, values, 0, len(p), True)
    prefix_value = received(prefix, values, 0, len(p))
    options = {
        "nearest": (make_group(p, rounded, values, 0, len(p), True),
                    received(rounded, values, 0, len(p))),
        "prefix": (prefix_group, prefix_value),
    }

    def anchor_adjust(delta):
        assert prefix[anchor] + delta >= 0
        group = shift_group(prefix_group, p[anchor], prefix[anchor] - p[anchor], delta)
        return group, total(prefix_value, (delta * value for value in values[anchor]))

    options["anchor_exact"] = anchor_adjust(deficit)
    for bits in spec["anchor_significands"]:
        delta = round_signed(deficit, bits)
        assert significand(delta) <= bits
        options[f"anchor_{bits}"] = anchor_adjust(delta)
    for bits in spec["scale_significands"]:
        scale = round_ratio(mass, code_mass, bits) if code_mass else step
        assert significand(scale) <= bits
        decoded = [code * scale for code in codes]
        options[f"scale_{bits}"] = (
            make_group(p, decoded, values, 0, len(p), True),
            received(decoded, values, 0, len(p)),
        )
    return wide, original, options, anchor_bits, scale_bits


def checked_row(tiles, extent, value_bounds, amplitude, denominator, limit):
    results = {}
    for policy in tiles[0][2]:
        a = b = (0,) * len(value_bounds)
        d = e = 0
        groups = ()
        keys = matched = narrow = 0
        for wide, original, options, size in tiles:
            trial, approximation = options[policy]
            d += wide[1]
            a = total(a, original)
            trial_mass = e + trial[1] + trial[2]
            candidate = keep(groups, trial, limit)
            # Equal prefix mass removes the rational mismatch term.
            if d == trial_mass:
                errors = interval(candidate, 0, 1, shifts=True)
                good = all(denominator * max(abs(lo), abs(hi)) <= amplitude * d
                           for lo, hi in errors)
            else:
                good = certifies(candidate, d, trial_mass, value_bounds, amplitude,
                                 denominator, "fused_shift")
            if good:
                groups = candidate
                b = total(b, approximation)
                e = trial_mass
                keys += size
                narrow += 1
                matched += d == e
            else:
                groups = keep(groups, wide, limit)
                b = total(b, original)
                e += wide[1]
            assert exact_suffix_check(a, b, d, e, value_bounds, amplitude, denominator, False)
        assert min(d, e) > 0
        error = max(abs(d * y - e * x) for x, y in zip(a, b, strict=True))
        assert denominator * error <= amplitude * d * e
        results[policy] = dict(keys=keys, extent=extent, tiles=narrow, equal_mass=matched,
                               error=[error, amplitude * d * e])
    return results


def controls(spec):
    lattice = 1 << spec["probability_lattice_padding_bits"]
    values = ((2, -1), (-3, 5), (1, 0), (0, 7))
    profiles = Counter()
    for p0, cap in product(product(range(5), repeat=4), (3, 7, 15, 255)):
        p = [x * lattice for x in p0]
        step = covering_step(max(p), cap)
        codes = prefix_codes(p, step, cap)
        scale = Fraction(sum(p), sum(codes)) if any(codes) else Fraction(0)
        exact_bits = dyadic_ratio_bits(sum(p), sum(codes)) if any(codes) else 0
        if scale:
            assert (exact_bits is not None) == (scale.denominator.bit_count() == 1)
            if exact_bits is not None:
                assert exact_bits == significand(scale.numerator)
        wide, original, options, _, _ = prepare(p, values, cap, spec)
        q = [step * i for i in codes]
        anchor = p.index(max(p))
        error = sum(p) - sum(q)
        for name, delta in [("anchor_exact", error), *(
            (f"anchor_{bits}", round_signed(error, bits)) for bits in spec["anchor_significands"]
        )]:
            expected = corrected(q, anchor, delta)
            checks = (make_group(p, expected, values, 0, len(p), True),
                      received(expected, values, 0, len(p)))
            assert options[name] == checks
        assert wide[1] == sum(p) and original == received(p, values, 0, len(p))
        assert options["anchor_exact"][0][2] == 0
        profiles["short_tiles"] += 1
    assert dyadic_ratio_bits(48, 9) is None
    assert dyadic_ratio_bits(48, 12) == 1
    assert dyadic_ratio_bits(63, 24) == 5
    return profiles


def run(spec):
    capture = json.loads(CAPTURE_PROTOCOL.read_bytes())
    counts = {}
    representation = {}
    records = []
    pad = spec["probability_lattice_padding_bits"]
    for head, rows, values, _, _ in heads(capture):
        bounds = tuple((min(column), max(column)) for column in zip(*values, strict=True))
        amplitude = max(max(abs(lo), abs(hi)) for lo, hi in bounds)
        for index, row in enumerate(rows):
            p = [value << pad for value in row]
            for width, bits in product(spec["key_tiles"], spec["probability_bits"]):
                cap = (1 << bits) - 1
                tiles = []
                ledger = representation.setdefault(f"{width}/{bits}", Counter())
                for start in range(0, len(p), width):
                    end = min(start + width, len(p))
                    wide, original, modes, correction, scale = prepare(
                        p[start:end], values[start:end], cap, spec)
                    tiles.append((wide, original, modes, end - start))
                    ledger["tiles"] += 1
                    ledger[f"anchor_bits_{correction}"] += 1
                    ledger[f"scale_bits_{scale}"] += 1
                for denominator in spec["tolerance_denominators"]:
                    modes = checked_row(tiles, len(p), bounds, amplitude, denominator,
                                        spec["group_limit"])
                    for policy, item in modes.items():
                        totals = counts.setdefault(f"{width}/{bits}/{denominator}/{policy}", Counter())
                        for key in ("keys", "extent", "tiles", "equal_mass"):
                            totals[key] += item[key]
                        totals["rows"] += 1
                    records.append(dict(head=head, row=index, tile=width, bits=bits,
                                        tolerance=denominator, results=modes))
    return dict(records=records, counts=counts, representation=representation, controls=controls(spec))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    report = run(json.loads(PROTOCOL.read_bytes()))
    output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    (output / "cases.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps(dict(rows=len(report["records"]), controls=report["controls"])), flush=True)


if __name__ == "__main__":
    main()
