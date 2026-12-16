"""Verify ray-aligned precision certificates before a learned RMS readout."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import io
from itertools import product
import json
from math import isqrt
from pathlib import Path
from zipfile import ZipFile

from block_energy_dual import dual_bounds, frozen_inputs
from learned_column_observer import inner, nearest, rounded
from learned_column_observer_inputs import ROOT, checked
from receiver_probes import measurements


PROTOCOL = ROOT / "data/receiver-ray-alignment-20261216/protocol.json"
GEOMETRY = "reports/statistics/2026-12-16-block-energy-dual/evidence.zip"


def upward(value):
    return -(-value.numerator//value.denominator)


def root_up(value):
    low = isqrt(value)
    return low+(low*low != value)


def allow(upper, lower, scale, k):
    return 4*k**4*upper <= (4*k*k-1)*scale*scale*lower


def ray_energy(reference, candidate, epsilon):
    a = inner(reference, reference)+epsilon
    c = inner(candidate, candidate)+epsilon
    b = inner(reference, candidate)+epsilon
    return a, b, c


def exact_ray(a, b, c, k):
    return b > 0 and 4*k**4*(a*c-b*b) <= (4*k*k-1)*a*c


def source_stats(x, e, width):
    result = []
    for j in range(len(e)):
        base = x[j*width:(j+1)*width]
        residual = e[j]
        q = [a+b for a, b in zip(base, residual, strict=True)]
        ex, ee, eq = inner(base, base), inner(residual, residual), inner(q, q)
        twice_cross = eq-ex-ee
        assert twice_cross == 2*inner(base, residual)
        result.append((ex, ee, twice_cross))
    return result


def corrected(stats, subset, m, scale):
    drift = m-scale
    return [drift*drift*ex + ((m*m*ee + m*drift*cross) if j in subset else 0)
            for j, (ex, ee, cross) in enumerate(stats)]


def nominal_scale(stats, subset, scale):
    ex = sum(s[0] for s in stats)
    ee = sum(stats[j][1] for j in subset)
    cross = sum(stats[j][2] for j in subset)
    eq = ex+ee+cross
    if eq == 0:
        return scale
    return max(1, nearest(scale*(2*ex+cross), 2*eq))


def residual_coefficient_energy(coordinate, width):
    energy = []
    for row in coordinate["records"]:
        explicit = []
        for j, encoded in enumerate(row["encoded"]):
            coefficients = row["coefficients"][j*width:(j+1)*width]
            squares = [(a-(code << encoded["shift"]))**2
                       for a, code in zip(coefficients, encoded["codes"], strict=True)]
            explicit.append(sum(squares))
        energy.append(explicit)
    return energy


def projection_cap(x_obs, e_obs, coefficient_energy, energies, subset, m, scale, realized):
    value = 0
    drift = m-scale
    for (bias, x), (_, e), metric, actual in zip(
            x_obs, e_obs, coefficient_energy, realized, strict=True):
        center = drift*bias
        radius = 0
        for j, (left, right) in enumerate(zip(x, e, strict=True)):
            ec, er = right if j in subset else (0, 0)
            center += m*ec+drift*left[0]
            triangle = m*er+abs(drift)*left[1]
            radius += min(triangle, root_up(metric[j]*energies[j]))
        assert center-radius <= actual <= center+radius
        value += (abs(center)+radius)**2
    return value


def amended_cap(geometry, divisor, energy, projected, drift, bias_norms):
    mask = sum(1 << j for j, amount in enumerate(energy) if amount)
    if not mask:
        return drift*drift*bias_norms[0]
    live = [amount for amount in energy if amount]
    _, plain, _ = dual_bounds(geometry["plain"][str(mask)], live, divisor)
    _, complement, _ = dual_bounds(geometry["projected"][str(mask)], live, divisor)
    if not drift:
        return upward(min(plain, complement+projected))
    # Preserve the bias on both the full and projected paths.
    full = (root_up(upward(plain))+abs(drift)*root_up(bias_norms[0]))**2
    orthogonal = (root_up(upward(complement))+abs(drift)*root_up(bias_norms[1]))**2
    return min(full, orthogonal+projected)


def controls(scale):
    # A positive scaling is invisible for unit normalization.
    a, b, c = ray_energy([17, 0], [34, 0], 0)
    assert exact_ray(a, b, c, 64)
    for x, e, m in product(range(-4, 5), range(-4, 5), (scale-5, scale, scale+5)):
        stats = source_stats([x], [[e]], 1)
        for active in ((), (0,)):
            d = m*(e if active else 0)+(m-scale)*x
            assert corrected(stats, active, m, scale) == [d*d]
    # With regularization and affine bias, the algebraic residual has
    # a real stabilizer component as well as a nonzero bias component.
    reference, candidate, epsilon = [5, 1], [9, 1], 3
    a, b, c = ray_energy(reference, candidate, epsilon)
    m = scale//2
    transformed = [m*v-scale*u for u, v in zip(reference, candidate, strict=True)]
    assert inner(transformed, transformed)+epsilon*(m-scale)**2 == (
        m*m*c-2*m*scale*b+scale*scale*a)


def replay(cfg, probe, prior, spec, captured):
    matrix, rows, bias, epsilon, info = captured
    coord = probe["profiles"]["coordinate"]
    directions = [row["direction"][0][0] for row in coord["records"]]
    width = spec["physical_k"]
    metric = residual_coefficient_energy(coord, width)
    scale = 1 << cfg["scale_fraction_bits"]
    controls(scale)
    total_bias = inner(bias, bias)
    bias_norms = total_bias, total_bias-sum(bias[j]**2 for j in directions)
    counts, witness = Counter(), {}
    cases = zip(probe["cases"], prior["cases"], strict=True)
    for row_id, x in zip(info["selected"], rows, strict=True):
        reference = [inner(x, w)+b for w, b in zip(matrix, bias, strict=True)]
        x_obs = measurements(x, coord, width, True, True)
        for bits in spec["widths"]:
            deltas = rounded(x, bits, width)
            stats = source_stats(x, deltas, width)
            error = measurements([v for d in deltas for v in d], coord, width, True, False)
            block_outputs = [[inner(row[j*width:(j+1)*width], d) for row in matrix]
                             for j, d in enumerate(deltas)]
            for mask in range(1, 1 << len(deltas)):
                saved, old = next(cases)
                assert (row_id, bits, mask) == (saved["row"], saved["bits"], saved["mask"]) == (
                    old["row"], old["bits"], old["mask"])
                subset = [j for j in range(len(deltas)) if mask & (1 << j)]
                perturbation = [sum(block_outputs[j][i] for j in subset) for i in range(len(reference))]
                candidate = [a+b for a, b in zip(reference, perturbation, strict=True)]
                a, b, c = ray_energy(reference, candidate, epsilon)
                assert a-epsilon == saved["reference"] and inner(perturbation, perturbation) == saved["error"]
                suggested = nominal_scale(stats, subset, scale)
                choices = {scale, suggested}
                if suggested != scale:
                    drift = suggested-scale
                    choices.update(scale+(h if drift > 0 else -h) for h in cfg["scale_correction_limits"]
                                   if h <= abs(drift) and h < scale)
                observed = {}
                for m in choices:
                    drift = m-scale
                    energy = corrected(stats, subset, m, scale)
                    for j, block in enumerate(deltas):
                        scaled = [drift*v+(m*d if j in subset else 0)
                                  for v, d in zip(x[j*width:(j+1)*width], block, strict=True)]
                        assert inner(scaled, scaled) == energy[j]
                    resultant = [m*v-scale*u for u, v in zip(reference, candidate, strict=True)]
                    projected = projection_cap(x_obs, error, metric, energy, subset, m, scale,
                                               [resultant[i] for i in directions])
                    upper = amended_cap(prior["geometry"], prior["divisor"], energy, projected,
                                        drift, bias_norms)
                    actual = inner(resultant, resultant)+epsilon*drift*drift
                    assert actual == m*m*c-2*m*scale*b+scale*scale*a
                    full = upper+epsilon*drift*drift
                    assert full >= actual >= 0
                    if m == scale:
                        full = min(full, scale*scale*old["upper"]["weighted_power"])
                    observed[m] = full
                lo = old["reference_lower"]+epsilon
                for k, truth in zip(spec["tolerance_denominators"], saved["exact"], strict=True):
                    key = f"{bits}/{k}"
                    baseline = allow(old["upper"]["weighted_power"], lo, 1, k)
                    best = min(observed, key=lambda m: (observed[m], m))
                    decision = {
                        "visible": truth,
                        "exact_ray": exact_ray(a, b, c, k),
                        "baseline": baseline,
                        "same_scale": allow(observed[scale], lo, scale, k),
                        "source_scale": allow(min(observed[suggested], observed[scale]), lo, scale, k),
                        "other_scales": allow(observed[best], lo, scale, k),
                        "source_scale_exact_displacement": allow(
                            min(scale*scale*saved["error"], suggested*suggested*c-2*suggested*scale*b+scale*scale*a),
                            a, scale, k),
                    }
                    for name, flag in decision.items():
                        counts[f"{key}/{name}"] += flag
                    assert not decision["exact_ray"] or truth
                    assert not (decision["same_scale"] or decision["source_scale"] or
                                decision["other_scales"] or decision["source_scale_exact_displacement"]
                                ) or decision["exact_ray"]
                    if decision["other_scales"] and not decision["same_scale"]:
                        witness.setdefault(key, dict(row=row_id, mask=mask, suggested=suggested,
                                                     selected=best, same=observed[scale],
                                                     aligned=observed[best], scale=scale))
                counts["cases"] += 1
    assert next(cases, None) is None and counts["cases"] == 672
    assert counts["8/32/baseline"] == 273 and counts["8/64/baseline"] == 112
    return dict(counts=counts, witnesses=witness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    cfg = json.loads(PROTOCOL.read_bytes())
    _, probe, spec, captured = frozen_inputs()
    with ZipFile(io.BytesIO(checked(GEOMETRY, cfg["geometry_sha256"]))) as archive:
        old = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    result = replay(cfg, probe, old, spec, captured)
    target.mkdir(parents=True, exist_ok=True)
    (target/"summary.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(json.dumps(result["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
