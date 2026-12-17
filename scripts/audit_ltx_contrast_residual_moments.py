"""Check signed low-rank error moments across normalized contrast branches."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from math import e, fsum, hypot, isclose, sqrt
from pathlib import Path

from audit_ltx_normalized_contrast import DIVISORS, error_geometry
from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES
from ltx_norm2_lowering_comparison import EPSILON, load_norm_operator, norm_sources
from normalized_contrast_bound import Region, difference, dot, norm, normalize, silu, silu_derivative
from normalized_receiver_bounds import rms_energy_bounds


def branch(vector, residual, epsilon, composed):
    n = len(vector)
    radius = norm(residual)
    length = norm(vector)
    regularizer = sqrt(n * epsilon)
    denominator = hypot(length, regularizer)
    axis = tuple(v / denominator for v in vector)
    scale = sqrt(n) / denominator
    normalized = tuple(v*scale for v in vector)
    candidate = silu(normalized) if composed else normalized
    diagonal = tuple(scale*silu_derivative(v) for v in normalized) if composed else (scale,)*n
    baseline = tuple(d*h for d, h in zip(diagonal, residual, strict=True))
    response = tuple(-d*v for d, v in zip(diagonal, axis, strict=True))
    projection = dot(axis, residual)
    floor = hypot(max(0., length - radius), regularizer)
    # ||D²(N)|| <= 2 sqrt(n/3) / floor², ||D(N)|| <= sqrt(n) / floor.
    numerator = 2*sqrt(n/3)
    if composed:
        numerator = (1 + 1/e)*numerator + n/2
    remainder = numerator * (radius/floor)**2 / 2
    return candidate, baseline, response, projection, remainder, axis, diagonal


def terminal_energy(baseline, changes, coefficients):
    base = dot(baseline, baseline)
    left, right = changes
    a, b = coefficients
    correction = fsum((a*a*dot(left, left), 2*a*b*dot(left, right), b*b*dot(right, right)))
    mixed = 2 * fsum((a*dot(baseline, left), b*dot(baseline, right)))
    squared = fsum((base, correction, mixed))
    roundoff = 1e-12 * (base + abs(correction) + abs(mixed))
    assert squared >= -roundoff and correction >= -roundoff
    return sqrt(max(0., squared)), sqrt(max(0., squared + roundoff)), sqrt(base) + sqrt(max(0., correction) + roundoff)


def four_independent(axis0, axis1, diagonal0, diagonal1, u0, u1):
    n = len(axis0)
    empty = (0.,)*n
    span = []
    rows = (axis0 + empty, empty + axis1,
            tuple(-d*u for d, u in zip(diagonal0, u0, strict=True))
            + tuple(d*u for d, u in zip(diagonal1, u0, strict=True)),
            tuple(-d*u for d, u in zip(diagonal0, u1, strict=True))
            + tuple(d*u for d, u in zip(diagonal1, u1, strict=True)))
    for row in rows:
        length = norm(row)
        if not length:
            return False
        v = tuple(x/length for x in row)
        for known in span:
            projection = dot(known, v)
            v = tuple(x - projection*q for x, q in zip(v, known, strict=True))
        tail = norm(v)
        if tail < 1e-8:
            return False
        span.append(tuple(x/tail for x in v))
    return True


def finite_rms_contrast(y0, y1, e0, e1, epsilon):
    """Use ten lane reductions followed by four scalar normalizations."""
    vectors = (y0, y1, e0, e1)
    gram = {(i, j): dot(vectors[i], vectors[j]) for j in range(4) for i in range(j+1)}
    n = len(y0)
    candidate = tuple(sqrt(gram[i, i] + n*epsilon) for i in range(2))
    increments = tuple(fsum((2*gram[i, i+2], gram[i+2, i+2])) for i in range(2))
    reference = tuple(sqrt(fsum((gram[i, i], increments[i], n*epsilon))) for i in range(2))
    a0, a1 = (sqrt(n)/length for length in reference)
    offset0, offset1 = (-(sqrt(n)*delta)/(ref*got*(ref+got))
                        for delta, ref, got in zip(increments, reference, candidate, strict=True))
    coefficients = (-offset0, offset1, -a0, a1)
    error = fsum((1 if i == j else 2)*coefficients[i]*coefficients[j]*value
                 for (i, j), value in gram.items())
    # The reference contrast uses the two wide reconstructed inputs.
    exact_coefficients = (-a0, a1, -a0, a1)
    ref = fsum((1 if i == j else 2)*exact_coefficients[i]*exact_coefficients[j]*value
               for (i, j), value in gram.items())
    return error, ref


def compare_pair(x0, x1, y0, y1, epsilon, composed):
    error0, error1 = difference(y0, x0), difference(y1, x1)
    c0, b0, u0, m0, r0, axis0, diagonal0 = branch(y0, error0, epsilon, composed)
    c1, b1, u1, m1, r1, axis1, diagonal1 = branch(y1, error1, epsilon, composed)
    baseline = difference(b0, b1)
    tangent, padded, unsigned = terminal_energy(baseline, (u0, u1), (-m0, m1))
    literal = norm(tuple(t-m0*a+m1*b for t, a, b in zip(baseline, u0, u1, strict=True)))
    assert isclose(literal, tangent, rel_tol=1e-9, abs_tol=1e-12)
    g0, g1 = (normalize(value, epsilon) for value in (x0, x1))
    if composed:
        g0, g1 = silu(g0), silu(g1)
    truth = difference(g0, g1)
    observed = difference(c0, c1)
    actual = difference(observed, truth)
    actual_norm = norm(actual)
    truth_energy = dot(truth, truth)
    if not composed:
        exact_error, exact_reference = finite_rms_contrast(y0, y1, error0, error1, epsilon)
        assert isclose(exact_error, actual_norm**2, rel_tol=1e-10, abs_tol=1e-12)
        assert isclose(exact_reference, truth_energy, rel_tol=1e-10, abs_tol=1e-12)
    assert abs(actual_norm - literal) <= r0 + r1 + 1e-11
    shape = Region.from_outputs(y0, y1, epsilon, composed)
    radii = error_geometry(x0, x1, y0, y1)
    separated, shared = shape.bounds(*radii)
    independent = []
    for length, radius in zip((shape.left_norm, shape.right_norm), radii[:2], strict=True):
        sse, _ = rms_energy_bounds(length, radius, (-radius, radius), epsilon*shape.channels, shape.channels)
        independent.append(shape.outer_slope*sqrt(sse))
    guarded = min(separated, sum(independent), shared, shape.local_gap_bound(*radii))
    caps = (guarded, unsigned + r0 + r1, padded + r0 + r1)
    assert min(caps) + 1e-10 >= actual_norm
    sufficient_rank = len(y0) >= 8 and all(a or b for a, b in zip(diagonal0, diagonal1, strict=True))
    full_correction = sufficient_rank and four_independent(axis0, axis1, diagonal0, diagonal1, u0, u1)
    return actual_norm**2, truth_energy, dot(observed, observed), caps, full_correction


def controls():
    count = 0
    inputs = ((0., 0.), (0.25, 1.), (1., 0.25), (1., -1.), (-1., 1.))
    for y0, y1, e0, e1, composed in product(inputs, inputs, inputs, inputs, (False, True)):
        x0 = tuple(y + 0.01*d for y, d in zip(y0, e0, strict=True))
        x1 = tuple(y + 0.01*d for y, d in zip(y1, e1, strict=True))
        compare_pair(x0, x1, y0, y1, 0.03, composed)
        count += 1
    # Identical individual magnitudes and radial projections can leave different
    # interaction with the baseline at a join. Use rank-one correction e1 here.
    positive = terminal_energy((1., 1.), ((1., 0.), (0., 0.)), (1., 0.))
    negative = terminal_energy((-1., 1.), ((1., 0.), (0., 0.)), (1., 0.))
    assert positive[2] == negative[2] and isclose(positive[0], sqrt(5)) and negative[0] == 1.
    return count + 1


def pool(rows):
    error, reference, candidate = [fsum(row[i] for row in rows) for i in range(3)]
    caps = {name: sqrt(fsum(row[3][i]**2 for row in rows))
            for i, name in enumerate(("prior", "unsigned", "signed"))}
    admitted = {name: [k for k in DIVISORS if (k+1)*cap < sqrt(candidate) - 1e-10]
                for name, cap in caps.items()}
    assert all(error*k*k <= reference for choices in admitted.values() for k in choices)
    actual = [k for k in DIVISORS if reference > 0 and error*k*k <= reference]
    return dict(error=error, reference=reference, candidate=sqrt(candidate), caps=caps, decisions=admitted,
                actual=actual, full_correction_edges=sum(row[4] for row in rows))


def study():
    capture = f"{CAPTURE}/report.json.gz"
    packed = (ARCHIVE / capture).read_bytes()
    manifest = json.loads((ARCHIVE / "index.json").read_bytes())
    input_entry, = [r for r in manifest["files"] if r["archive"] == capture]
    assert sha256(packed).hexdigest() == input_entry["archive_sha256"]
    report = json.loads(gzip.decompress(packed))
    identities, provenance = norm_sources(report)
    pairs = {"horizontal": [(i, i+1) for i in range(0, 32, 2)], "temporal": [(i, i+16) for i in range(16)]}
    outcomes = []
    summary = Counter()
    for operator in report["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        shape, reference, candidates = load_norm_operator(operator, identities)
        width = 32 * shape[1]
        for region in range(shape[0]):
            begin = region * width
            r = tuple(tuple(reference[begin+i:begin+width:32]) for i in range(32))
            results = {}
            for mode in SCHEMES:
                y = tuple(tuple(candidates[mode][begin+i:begin+width:32]) for i in range(32))
                results[mode] = {}
                for (axis, edges), composed in product(pairs.items(), (False, True)):
                    name = f"{axis}-silu" if composed else axis
                    rows = [compare_pair(r[i], r[j], y[i], y[j], EPSILON, composed) for i, j in edges]
                    result = pool(rows)
                    results[mode][name] = result
                    for method, thresholds in result["decisions"].items():
                        summary.update(f"{mode}/{name}/{method}/{k}" for k in thresholds)
                    summary.update(f"{mode}/{name}/actual/{k}" for k in result["actual"])
            outcomes.append(dict(operator=operator["operator"], region=region, channels=shape[1], results=results))
    assert len(outcomes) == 105 and len({row["operator"] for row in outcomes}) == 20
    return dict(records=outcomes, summary=summary, provenance=provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    checked = controls()
    result = study() | {"controls": checked}
    payload = json.dumps(result, allow_nan=False, sort_keys=True).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Validated {checked} controls and 105 paired activation regions.")
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
