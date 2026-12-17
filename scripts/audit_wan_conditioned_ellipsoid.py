"""Compare directional and norm certificates at a common RMSNorm receiver."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from math import frexp, ldexp, sqrt
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import FORMATS, encode, packets
from audit_wan_protected_output import PANEL, TOLERANCES
from coordinate_protection import conditioned_chord
from ellipsoid_cone import cone_tangent_squared, quadratic_maximum
from learned_rank_geometry_inputs import wan
from ltx_norm2_lowering_comparison import EPSILON, compare, energy
from protected_normalization_radius import point_limit


RANKS = (0, 1, 4, 8, 16, 32, 48, 64, 80, 96, 112, 120, PANEL)
MARGIN = 2e-10


def cone_test(axis, center, scales, radius_squared, divisor):
    """Test a ball mapped into the final coordinate axes before normalization."""
    tail = len(axis) - len(scales)
    tangent = cone_tangent_squared(divisor)
    axial = np.dot(center, axis)
    direction = scales * axis[tail:]
    front = axial - sqrt(radius_squared) * np.linalg.norm(direction)
    off_axis = center - axial * axis
    constant = energy(off_axis) - tangent * axial**2
    if radius_squared and len(scales):
        matrix = np.diag(np.square(scales)) - (1 + tangent) * np.outer(direction, direction)
        linear = scales * center[tail:] - (1 + tangent) * axial * direction
        upper, witness = quadratic_maximum(matrix, linear, constant, radius_squared)
    else:
        upper = witness = constant
    length = max(np.linalg.norm(center), (max(scales, default=0.0) * sqrt(radius_squared)))
    # Keep a buffer against binary64 cancellation, including in the dual solve.
    margin = MARGIN * length
    passes = front > margin and upper < -margin * length
    fails = front < -margin or witness > margin * length
    return bool(passes), bool(fails), float(upper - witness)


def controls():
    count = 0
    for angle, shift, scale, radius, divisor in product(
            (0., 0.1, 0.7, 1.4), (-2., -0.5, 0., 0.1, 0.7), (0., 0.4, 2.),
            (0., 0.3, 1.), TOLERANCES):
        axis = np.array([np.cos(angle), np.sin(angle)])
        center = np.array([axis[0], axis[1] + shift])
        passes, fails, gap = cone_test(axis, center, np.array([scale]), radius**2, divisor)
        points = np.column_stack((np.full(2, center[0]), center[1] + np.array([-1, 1])*scale*radius))
        worst = max(energy(point / np.linalg.norm(point) - axis) for point in points)
        # A two-dimensional pointed cone is convex, hence the endpoints suffice.
        if abs(worst - 1/divisor**2) > 1e-8:
            assert (passes, fails) == (worst < 1/divisor**2, worst > 1/divisor**2)
        assert abs(gap) < 1e-8
        count += 1
    return count


def inspect(residual, narrow, wide, frame, head):
    left, scales, right = frame
    source_energy = energy(residual)
    source_coefficients = right @ residual
    measured = scales * source_coefficients
    head_slice = slice(head*PANEL, (head+1)*PANEL)
    tail_slice = slice((1-head)*PANEL, (2-head)*PANEL)
    mixed = narrow.copy()
    mixed[head_slice] = wide[head_slice]
    anchor = energy(wide[head_slice]) + len(wide)*EPSILON
    mixed_tail = energy(mixed[tail_slice])
    encoded = np.r_[sqrt(anchor), left.T @ mixed[tail_slice]]
    axis = encoded / np.linalg.norm(encoded)
    true_tail = wide[tail_slice]
    np.testing.assert_allclose(encoded[1:] - measured, left.T @ true_tail, atol=1e-12, rtol=1e-9)
    actual = compare(wide, mixed)[1] / len(wide)
    oracle = conditioned_chord(anchor, mixed_tail, energy(mixed - wide))
    minimal = {str(d): dict(anchor=None, sphere=None, cone=None, witness=None) for d in TOLERANCES}
    verdicts = {}
    gap = 0.
    for rank in RANKS:
        tail_energy = max(0., source_energy - energy(source_coefficients[:rank]))
        assert source_energy - energy(source_coefficients[:rank]) >= -MARGIN*source_energy
        remaining = scales[rank:]
        bound = energy(measured[:rank]) + (float(remaining[0])**2 * tail_energy if len(remaining) else 0.)
        center = encoded.copy()
        center[1:rank+1] -= measured[:rank]
        across = {}
        for divisor in TOLERANCES:
            budget = divisor**-2
            cone, witness, dual_gap = cone_test(axis, center, remaining, tail_energy, divisor)
            gap = max(gap, dual_gap / energy(encoded))
            decision = dict(anchor=point_limit(anchor, bound) < budget - MARGIN,
                            sphere=conditioned_chord(anchor, mixed_tail, bound) < budget - MARGIN,
                            cone=cone, witness=witness)
            assert not (cone and witness)
            if decision["anchor"] or decision["sphere"] or cone:
                assert actual <= budget + MARGIN
                assert not witness
            for name in ("anchor", "sphere", "cone"):
                if decision[name] and minimal[str(divisor)][name] is None:
                    minimal[str(divisor)][name] = rank
            if witness:
                minimal[str(divisor)]["witness"] = rank
            across[str(divisor)] = decision
        verdicts[str(rank)] = across
    for ranks in minimal.values():
        if ranks["cone"] is not None and ranks["witness"] is not None:
            assert ranks["witness"] < ranks["cone"]
    return dict(head=head, actual_squared_rms=float(actual), oracle_chord_squared=float(oracle),
                ranks=minimal, decisions=verdicts, normalized_dual_gap=gap, source_terms=len(residual))


def study():
    records = []
    summary = Counter()
    for case in wan(outputs=2*PANEL):
        spans = packets(case)
        exponent = frexp(float(np.max(np.abs(case.weights))))[1]
        weights = np.ldexp(case.weights, -exponent)
        assert not np.any(case.bias)
        frames = tuple(np.linalg.svd(half, full_matrices=False) for half in np.split(weights, 2))
        for row, raw in enumerate(case.inputs):
            scale = max(1., float(max(map(abs, raw))))
            wide = weights @ (np.asarray(raw, dtype=float) / scale)
            for fmt in FORMATS:
                source, codes, _, shift, _ = encode(raw, spans, [()] * len(spans), fmt)
                unit = ldexp(1., -shift) / scale
                residual = np.asarray([q - x for q, x in zip(codes, source, strict=True)]) * unit
                narrow = weights @ (np.asarray(codes, dtype=float)*unit)
                for head in range(2):
                    record = inspect(residual, narrow, wide, frames[1-head], head)
                    records.append(dict(identity=case.identity, row=row, format=fmt, route=case.route, **record))
                    for divisor, ranks in record["ranks"].items():
                        if record["actual_squared_rms"] <= int(divisor)**-2:
                            summary[f"{case.route}/{divisor}/actual"] += 1
                        for method, rank in ranks.items():
                            if rank is not None:
                                summary[f"{case.route}/{divisor}/{method}/{rank}"] += 1
    assert len(records) == 96
    return dict(records=records, counts=summary, controls=controls())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    report = study()
    payload = json.dumps(report, allow_nan=False, sort_keys=True).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps(report["counts"], sort_keys=True))
    print(f"Checked {report['controls']} endpoint controls and {len(report['records'])} Wan cases.")


if __name__ == "__main__":
    main()
