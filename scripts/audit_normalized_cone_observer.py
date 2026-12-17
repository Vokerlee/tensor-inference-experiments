"""Compare spectral summaries with full receiving geometry on frozen operands."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from ellipsoid_cone import cone_tangent_squared, containment, envelope, scaled_covariance
from learned_rank_geometry_inputs import gemm, sana, wan
from normalized_receiver_bounds import ellipsoid_axial_diagonal
from receiver_rank_observer import groups


ROOT = Path(__file__).resolve().parents[1]
RANKS = (0, 4)
FORMATS = (8, 4)
DIVISORS = (16, 32, 64, 128)
MAJORANTS = (0, 1, 4, 8)


def controls():
    rng = np.random.default_rng(20261217)
    checked = 0
    for dimensions in (3, 8, 17):
        for attempt in range(10):
            weights = rng.normal(size=(dimensions, 2 * dimensions))
            spectrum, directions = scaled_covariance(weights)
            center = rng.normal(size=dimensions)
            axis = rng.normal(size=dimensions)
            axis /= np.linalg.norm(axis)
            radius = (attempt + 1) / 8
            for count in (0, 1, 3):
                tail = spectrum[count] if count < dimensions else 0
                revised = np.maximum(spectrum, tail)
                full = directions * np.sqrt(revised)
                reduced = envelope(center, axis, spectrum, directions, count)
                a = containment(center, axis, full, radius, 2)
                b = containment(*reduced, radius, 2)
                assert a[0] == b[0] and np.allclose(a[1:], b[1:], rtol=2e-8, atol=1e-10)
                checked += 1
    axis = np.asarray((1., 0.))
    for length in (4., 10., 64.):
        for radial in (1., 3.):
            for transverse in (1., 2., 4.):
                length_bound = ellipsoid_axial_diagonal(length, radial, transverse)
                factor = np.diag((radial, transverse))
                for divisor in DIVISORS:
                    front, upper, witness = containment(length * axis, axis, factor, 1, divisor)
                    assert front and (upper <= 0) == (length_bound * divisor**2 <= 1)
                    assert abs(upper - witness) <= 1e-8
                    checked += 1
    return checked


def cases():
    for case in gemm():
        if case.receiver == "local":
            yield case
    yield from wan()
    for case in sana():
        if case.receiver == "local":
            yield case


def geometry(weights, rank):
    gram = weights @ weights.T
    responses = None
    if rank:
        signs = np.where(weights[np.argmax(gram.diagonal())] >= 0, 1., -1.)
        responses = groups(weights, weights.shape[1], rank, signs)
        gram -= responses @ responses.T
    else:
        signs = None
    spectrum, vectors = np.linalg.eigh(gram)
    return np.maximum(0.0, spectrum[::-1]), vectors[:, ::-1], signs, responses


def assess(case, counters):
    magnitude = np.max(np.abs(case.weights))
    weights = case.weights / magnitude
    rows = []
    for rank in RANKS:
        spectrum, vectors, signs, responses = geometry(weights, rank)
        full = vectors * np.sqrt(spectrum)
        for bits in FORMATS:
            errors, ideal, observed = case.finite(bits)
            for index, (delta, ref, returned) in enumerate(zip(errors, ideal, observed, strict=True)):
                y_norm, r_norm = np.linalg.norm(returned), np.linalg.norm(ref)
                if not y_norm or not r_norm:
                    rows.append(dict(rank=rank, bits=bits, row=index, unavailable=True))
                    continue
                axis = returned / y_norm
                true_normalized_error = np.sum(np.square(axis - ref/r_norm))
                residual = delta * (magnitude / y_norm)
                budget = np.dot(residual, residual)
                if rank:
                    projected = groups(residual[None, :], weights.shape[1], rank, signs)[0]
                    budget = max(0.0, budget - np.dot(projected, projected))
                    center = axis - responses @ projected
                else:
                    center = axis
                axial = np.dot(axis, center)
                transverse = np.linalg.norm(center - axial * axis)
                shift = full.T @ axis
                axial_floor = axial - np.sqrt(budget * np.dot(shift, shift))
                projected_factor = full - np.outer(axis, shift)
                tangent_cap = np.sqrt(budget) * np.linalg.norm(projected_factor, ord=2)
                reduced = {j: envelope(center, axis, spectrum, vectors, min(j, len(axis))) for j in MAJORANTS}
                decisions = {}
                for divisor in DIVISORS:
                    target = 1 / divisor**2
                    actual = true_normalized_error <= target
                    front, maximum, witness = containment(center, axis, full, budget, divisor)
                    gap = maximum - witness
                    # The dual and feasible witness should meet to diagnostic
                    # precision on the evaluated unit-output geometry.
                    assert -1e-10 <= gap <= 1e-8, (case.identity, gap, maximum, witness)
                    values = {
                        "actual": bool(actual),
                        "full": bool(front and maximum <= -1e-12),
                        "decoupled": bool(axial_floor > 0 and
                                          ((transverse+tangent_cap)/axial_floor)**2 <= cone_tangent_squared(divisor)),
                    }
                    for count, compact in reduced.items():
                        valid, hi, _ = containment(*compact, budget, divisor)
                        assert hi + 1e-8 >= maximum, (case.identity, count, hi, maximum)
                        values[f"majorant{count}"] = bool(valid and hi <= -1e-12)
                    assert values["actual"] or not any(values.values()), (case.identity, values)
                    prefix = f"{case.domain}/{case.route}/{rank}/{bits}/{divisor}"
                    counters[f"{prefix}/cases"] += 1
                    for mode, value in values.items():
                        counters[f"{prefix}/{mode}"] += int(value)
                    decisions[divisor] = values
                rows.append(dict(rank=rank, bits=bits, row=index, true=float(true_normalized_error), decisions=decisions))
    return dict(domain=case.domain, identity=case.identity, route=case.route, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    checked = controls()
    counts = Counter()
    results = [assess(case, counts) for case in cases()]
    assert len(results) == 103
    report = dict(cases=results, counters=counts, controls=checked, numpy=np.__version__)
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"{checked} cone controls and {len(results)} frozen learned geometries", flush=True)


if __name__ == "__main__":
    main()
