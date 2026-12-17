"""Certify paired vector encodings from residuals visible during conversion."""

import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
import gzip
from hashlib import sha256
from heapq import heappop, heappush
from itertools import product
import json
from math import frexp, fsum, isclose, ldexp, sqrt
from pathlib import Path

from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES
from ltx_norm2_lowering_comparison import EPSILON, load_norm_operator, norm_sources
from normalized_contrast_bound import difference, dot, normalize


FORMATS = {"INT4": 4, "INT6": 6, "INT8": 8, "E4M3FN": 8}
DIVISORS = (8, 16, 32, 64, 128)
PAIRS = {"horizontal": [(i, i+1) for i in range(0, 32, 2)], "temporal": [(i, i+16) for i in range(16)]}
E4_POSITIVE = tuple(ldexp(float(index), -9) if index < 8 else
                    ldexp(float(8 + (index & 7)), (index >> 3) - 10) for index in range(127))


def nearest_e4(value):
    magnitude = abs(value)
    high = bisect_left(E4_POSITIVE, magnitude)
    if high == 0:
        return 0.
    if high == len(E4_POSITIVE):
        selected = E4_POSITIVE[-1]
    else:
        lo, hi = E4_POSITIVE[high-1:high+1]
        down, up = magnitude-lo, hi-magnitude
        selected = lo if down < up or (down == up and high % 2) else hi
    return -selected if value < 0 else selected


def encode(values, format_name):
    floating = format_name == "E4M3FN"
    limit = E4_POSITIVE[-1] if floating else (1 << (FORMATS[format_name]-1))-1
    maximum = max(map(abs, values))
    if not maximum:
        return (0.,)*len(values)
    mantissa, exponent = frexp(maximum/limit)
    scale = ldexp(1., exponent - int(mantissa == 0.5))
    if floating:
        return tuple(scale*nearest_e4(x/scale) for x in values)
    return tuple(scale * min(limit, max(-limit, round(x/scale))) for x in values)


def encode_pair(left, right, format_name):
    midpoint = tuple((x+y)/2 for x, y in zip(left, right, strict=True))
    contrast = tuple((y-x)/2 for x, y in zip(left, right, strict=True))
    mean = encode(midpoint, format_name)
    delta = encode(contrast, format_name)
    return (tuple(x-d for x, d in zip(mean, delta, strict=True)),
            tuple(x+d for x, d in zip(mean, delta, strict=True)))


def branch(wide, narrow, epsilon):
    residual = difference(wide, narrow)
    n = len(wide)
    wide_square = dot(wide, wide) + n*epsilon
    mixed = dot(wide, residual)
    residual_square = dot(residual, residual)
    increment = fsum((2*mixed, residual_square))
    wide_length = sqrt(wide_square)
    narrow_length = sqrt(wide_square + increment)
    factor = sqrt(n)/narrow_length
    shift = -sqrt(n)*increment / (wide_length*narrow_length*(wide_length+narrow_length))
    energy = fsum((shift*shift*(wide_square-n*epsilon), 2*shift*factor*mixed, factor*factor*residual_square))
    vector = tuple(shift*x + factor*r for x, r in zip(wide, residual, strict=True))
    return sqrt(n)/wide_length, wide_square-n*epsilon, max(0., energy), vector


@dataclass(frozen=True)
class Pair:
    reference: float
    left: float
    right: float
    joint: float

    def decide(self, divisor):
        budget = self.reference/divisor**2
        margin = 1e-12 * (self.reference + self.left + self.right)
        def eligible(error):
            return error == 0. or error <= budget-margin

        left, right, both = map(eligible, (self.left, self.right, self.joint))
        lower = (sqrt(self.left)-sqrt(self.right))**2
        upper = (sqrt(self.left)+sqrt(self.right))**2
        sure = eligible(upper)
        uncertain = not sure and lower <= budget + margin
        assert not sure or both
        assert not both or sure or uncertain
        single = 1 if left else (2 if right else 0)
        return single, sure, uncertain, both, left and right


def pair(left, right, y0, y1, epsilon):
    k0, s0, e0, h0 = branch(left, y0, epsilon)
    k1, s1, e1, h1 = branch(right, y1, epsilon)
    wide_delta = difference(left, right)
    reference = max(0., k0*k1*dot(wide_delta, wide_delta) + (k1-k0)*(k1*s1-k0*s0))
    cross = dot(h0, h1)
    joint = fsum((e0, e1, -2*cross))
    assert joint >= -1e-12 * (e0 + e1)
    if abs(joint) <= 1e-12 * (e0 + e1):
        # A near-zero Gram difference is evaluated as a norm in this replay.
        mixed = difference(h0, h1)
        joint = dot(mixed, mixed)
    for known, decoded, expected in ((left, y0, e0), (right, y1, e1)):
        error = difference(normalize(known, epsilon), normalize(decoded, epsilon))
        assert isclose(dot(error, error), expected, rel_tol=1e-9, abs_tol=1e-12)
    wide = difference(normalize(left, epsilon), normalize(right, epsilon))
    narrow = difference(normalize(y0, epsilon), normalize(y1, epsilon))
    error = difference(wide, narrow)
    assert isclose(dot(wide, wide), reference, rel_tol=1e-9, abs_tol=1e-12)
    assert isclose(dot(error, error), joint, rel_tol=1e-9, abs_tol=1e-12)
    return Pair(reference, e0, e1, joint)


def ceil_div(numerator, divisor):
    return -(-numerator//divisor)


def schedule(edges, verdicts, width, bits, profile, protocol, coupled=False):
    """Run a specified FIFO observer over a fixed producer calendar."""
    products, link, slack, capacity = profile
    spacing = ceil_div(width, 128)
    wide = 8*width
    narrow = ceil_div(width*bits, 8) + 4
    reserve = wide + 2*narrow
    first_products = (10 if protocol == "parallel" else 7)*width
    first_bytes = wide + 2*narrow
    prep_adds = 2*width if coupled else 0
    prep_time = max(ceil_div(prep_adds, products), ceil_div(wide, link)) + 1 if coupled else 0
    first_adds = 4*width if coupled else 0
    first_time = max(ceil_div(first_products+first_adds, products), ceil_div(first_bytes, link)) + 1
    # Revisit both wide and packed candidates and form both signed residual
    # outputs. Per lane: four products for the shifts/scales and one cross product.
    second_products = 5*width
    second_bytes = wide + 2*narrow
    second_adds = 2*width if coupled else 0
    second_time = max(ceil_div(second_products+second_adds, products), ceil_div(second_bytes, link)) + 1
    live = []
    pending = 0
    free = 0
    counts = Counter()
    for (i, j), verdict in zip(edges, verdicts, strict=True):
        single, sure, uncertain, both, _ = verdict
        if coupled:
            single = 0  # one branch cannot be decoded from only its own packet
        release = (max(i, j)+1)*spacing
        deadline = release + slack*spacing
        while live and live[0] <= release:
            heappop(live)
            pending -= reserve
        first_finish = max(release, free) + prep_time + first_time
        if first_finish > deadline:
            counts.update(["first_deadline"])
            continue
        if pending+reserve > capacity:
            counts.update(["capacity"])
            continue
        finish = first_finish
        counts["products"] += first_products
        counts["basis_adds"] += prep_adds + first_adds
        counts["local_bytes"] += first_bytes + (wide if coupled else 0)
        mask = 3 if sure else single
        if protocol == "parallel":
            mask = 3 if both else single
        elif protocol == "conditional" and uncertain:
            if first_finish+second_time <= deadline:
                finish += second_time
                counts["products"] += second_products
                counts["basis_adds"] += second_adds
                counts["local_bytes"] += second_bytes
                counts.update(["second"])
                mask = 3 if both else single
            else:
                counts.update(["second_deadline"])
        assert mask == single or (mask == 3 and both)
        narrow_count = mask.bit_count()
        assert finish <= deadline
        pending += reserve
        heappush(live, finish)
        free = finish
        counts["peak_retained"] = max(counts["peak_retained"], pending)
        counts["narrow_sites"] += narrow_count
        counts["boundary_saved"] += narrow_count * (4*width - narrow)
    assert counts["peak_retained"] <= capacity
    return counts


def controls():
    count = 0
    vectors = ((0., 0.), (0.25, 0.5), (1., 0.4), (-1., 0.9), (3., -2.))
    for x0, x1, format_name in product(vectors, vectors, FORMATS):
        evidence = pair(x0, x1, encode(x0, format_name), encode(x1, format_name), 0.03)
        for divisor in DIVISORS:
            evidence.decide(divisor)
            count += 1
    # Cancellation can admit the pair even when either conversion alone fails.
    assert Pair(1., .01, .01, 0.).decide(64) == (0, False, True, True, False)
    # Reinforcement can reject the pair with both individual conversions admissible.
    assert Pair(1., 1/8192, 1/8192, 1/2048).decide(64) == (1, False, True, False, True)
    evidence = [(0, False, True, True, False)]
    assert schedule([(0, 1)], evidence, 128, 4, (1024, 4096, 8, 4096), "conditional")["narrow_sites"] == 2
    assert schedule([(0, 1)], evidence, 128, 4, (1024, 4096, 2, 4096), "conditional")["second_deadline"] == 1
    assert schedule([(0, 1)], evidence, 128, 4, (1024, 4096, 8, 512), "parallel")["capacity"] == 1
    assert Pair(1., .01, 0., .01).decide(64)[0] == 2
    assert nearest_e4(1/1024) == 0. and nearest_e4(3/1024) == 1/256
    assert nearest_e4(440.) == 448. and nearest_e4(-448.) == -448.
    x0, x1 = (1., .49), (1., .51)
    assert encode(x0, "INT4") == encode(x1, "INT4")
    q0, q1 = encode_pair(x0, x1, "INT4")
    assert abs((q1[1]-q0[1])-.02) < .004
    return count + 10


def study():
    capture = f"{CAPTURE}/report.json.gz"
    packed = (ARCHIVE / capture).read_bytes()
    manifest = json.loads((ARCHIVE / "index.json").read_bytes())
    entry, = [r for r in manifest["files"] if r["archive"] == capture]
    assert sha256(packed).hexdigest() == entry["archive_sha256"]
    report = json.loads(gzip.decompress(packed))
    identities, provenance = norm_sources(report)
    profiles = tuple(product((128, 512, 2048), (512,), (4, 16), (2**14, 2**21)))
    choices = ("parallel", "conditional", "local-only")
    summary = {}
    cases = Counter()
    for operator in report["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        shape, _, candidates = load_norm_operator(operator, identities)
        n = shape[1]
        span = 32*n
        for region, route in product(range(shape[0]), SCHEMES):
            base = region*span
            x = tuple(tuple(candidates[route][base+i:base+span:32]) for i in range(32))
            for (format_name, bits), (axis, edges) in product(FORMATS.items(), PAIRS.items()):
                y = tuple(encode(xi, format_name) for xi in x)
                for coupled in (False, True):
                    coordinate_basis = "midpoint" if coupled else "site"
                    encodings = (encode_pair(x[i], x[j], format_name) if coupled else (y[i], y[j]) for i, j in edges)
                    results = [pair(x[i], x[j], *decoded, EPSILON)
                               for (i, j), decoded in zip(edges, encodings, strict=True)]
                    for divisor in DIVISORS:
                        key = f"{route}/{axis}/{format_name}/{divisor}/{coordinate_basis}"
                        verdicts = [result.decide(divisor) for result in results]
                        counts = summary.setdefault(key, dict(ideal=Counter(), service={}))
                        ideal = counts["ideal"]
                        for single, sure, uncertain, both, independent in verdicts:
                            ideal.update(pairs=1, both=int(both), single=int(bool(single) and not coupled),
                                         triangle=int(sure), query=int(uncertain),
                                         joint_only=int(both and not single),
                                         conflicting_singles=int(independent and not both),
                                         narrow_sites=2 if both else int(bool(single) and not coupled))
                        if divisor in (8, 16, 64, 128):
                            for profile, protocol in product(profiles, choices):
                                scenario = "/".join(map(str, (*profile, protocol)))
                                row = counts["service"].setdefault(scenario, Counter())
                                stats = schedule(edges, verdicts, n, bits, profile, protocol, coupled)
                                peak = max(row["peak_retained"], stats.pop("peak_retained", 0))
                                row.update(stats)
                                row["peak_retained"] = peak
            cases[route] += 1
    assert set(cases.values()) == {105}
    return dict(cases=cases, summary=summary, provenance=provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    result = study() | {"controls": controls()}
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Checked {result['controls']} controls and {result['cases']} matched conversion regions.")


if __name__ == "__main__":
    main()
