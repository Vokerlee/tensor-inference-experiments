"""Pay source observations that correct a narrow output rather than only testing it."""

import argparse
from collections import Counter
import gzip
import json
from math import frexp
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import FORMATS, encode, packets
from learned_rank_geometry_inputs import wan
from ltx_norm2_lowering_comparison import EPSILON, compare, energy
from measured_residual_ambiguity import compatible_alternatives, unresolved_direction
from measured_residual_correction import RANKS, controls, nullspace_witness, prepare, sign_basis, singular_basis
from protected_normalization_radius import point_limit


N = 128
TOLERANCES = (8, 16, 32, 64, 128)


def domain(reference, weights, head, transform):
    if transform == "rms":
        return reference, weights, energy(reference[head]) + len(reference)*EPSILON
    # Centering the entire output transforms errors of the unprotected lanes.
    # The protected exact part is their zero-sum subspace on the wide lanes.
    target = reference - np.mean(reference)
    protected = reference[head] - np.mean(reference[head])
    centered = weights - np.mean(weights, axis=0)
    return target, centered, energy(protected) + len(reference)*EPSILON


def observation_costs(width, directions, method):
    return dict(raw_residual_squares=width,
                observation_products=width*directions if method == "singular" else 0,
                observation_adds=width-directions if method == "signed" else width*directions-directions,
                observer_coefficients=width*directions if method == "singular" else 0,
                signed_mask_bits=width if method == "signed" else 0,
                correction_products=N*directions,
                correction_coefficients=N*directions,
                correction_additions=N*directions,
                native_tail_products=N*width)


def prepare_programs(weights):
    directions = singular_basis(weights)
    width = weights.shape[1]
    out = {}
    opposites = {}
    for method in ("signed", "singular"):
        out[method] = {}
        for count in RANKS:
            basis = (directions[:, :count] if method == "singular" else
                     sign_basis(width, count, directions[:, 0]))
            out[method][str(count)] = prepare(weights, basis)
            if method == "signed":
                opposites[str(count)] = nullspace_witness(weights, directions, basis)
    return out, opposites


def evaluate(raw, residual, wide, weights, target, floor_square, programs, head):
    width = len(raw)
    actual_error = weights @ residual
    uncorrected_energy = energy(actual_error)
    native = compare(target, target + actual_error)[1] / len(wide)
    report = {}
    for method, ranks in programs.items():
        modes = {}
        for count, program in ranks.items():
            correction, upper, only = program.observe(residual)
            remaining_error = actual_error-correction
            remaining = energy(remaining_error)
            actual = compare(target, target+remaining_error)[1] / len(wide)
            assert remaining <= upper + 1e-10
            assert uncorrected_energy <= only + 1e-10
            oracle = point_limit(floor_square, remaining)
            assert actual <= oracle + 1e-10
            # The decoder emits the N correction values only for the narrow
            # lanes. For LayerNorm the centering is that consumer's own step.
            raw_correction = np.zeros(len(wide))
            raw_correction[~head] = (observation_response(program, weights, head) @ (program.basis.T@residual))
            if np.any(weights[head]):
                centered_again = raw_correction-np.mean(raw_correction)
                np.testing.assert_allclose(centered_again, correction, rtol=3e-10, atol=1e-11)
            else:
                np.testing.assert_allclose(raw_correction, correction, rtol=3e-10, atol=1e-11)
            costs = observation_costs(width, program.directions, method)
            modes[count] = dict(remaining=remaining, upper=upper, observe_only_upper=only,
                                guaranteed_nonworsening_fraction=program.safe_fraction(residual),
                                corrected_rms=float(actual**.5), observed_unchanged_rms=float(native**.5),
                                costs=costs,
                                decisions={str(d): dict(actual_corrected=bool(actual <= 1/d**2),
                                                       actual=bool(native <= 1/d**2),
                                                       correction=point_limit(floor_square, upper) <= 1/d**2,
                                                       observe_only=point_limit(floor_square, only) <= 1/d**2)
                                           for d in TOLERANCES})
        report[method] = modes
    return dict(energy=uncorrected_energy, source_error=energy(residual),
                protected_norm=floor_square, methods=report)


def observation_response(program, weights, head):
    if not np.any(weights[head]):
        return program.response[~head]
    # Undo the global centering of a zero-filled correction. The centered
    # protected rows all equal the negative of its mean.
    return program.response[~head] - program.response[head][0]


def rounding(case, weights):
    samples = []
    spans = packets(case)
    for row, raw in enumerate(case.inputs):
        scale = max(1.0, float(max(map(abs, raw))))
        source = np.asarray(raw, dtype=float)/scale
        wide = weights@source
        entries = {}
        for fmt in FORMATS:
            x, q, _, shift, _ = encode(raw, spans, [()]*len(spans), fmt)
            delta = np.asarray([a-b for a,b in zip(q,x,strict=True)],dtype=float)/(scale*(1<<shift))
            entries[fmt] = delta
        samples.append((row,source,wide,entries))
    return samples


def study():
    records = []
    structural = []
    alternatives = []
    for case in wan(outputs=2*N):
        exponent = frexp(float(np.max(np.abs(case.weights))))[1]
        weights = np.ldexp(case.weights,-exponent)
        captured = rounding(case, weights)
        for head_number in range(2):
            head = (np.arange(2*N)//N == head_number)
            errors = weights.copy()
            errors[head] = 0.
            for transform in ("rms", "centered"):
                _, prepared, _ = domain(captured[0][2], errors, head, transform)
                programs, opposites = prepare_programs(prepared)
                structural.append(dict(identity=case.identity, route=case.route, head=head_number,
                                       continuation=transform, structural=opposites))
                if transform == "rms":
                    right_head = singular_basis(weights[head])
                    for rank in ("16","96"):
                        program = programs["singular"][rank]
                        restrictions, direction = unresolved_direction(weights[~head], right_head, program.basis)
                        for row, source, wide, variants in captured:
                            for fmt in ("int8","e4m3"):
                                witnesses = compatible_alternatives(source, variants[fmt], wide, weights,
                                                                    head, restrictions, direction, program)
                                alternatives.append(dict(identity=case.identity, route=case.route, head=head_number,
                                                         format=fmt, row=row, rank=rank, witnesses=witnesses))
                for row, source, wide, variants in captured:
                    target, _, floor_square = domain(wide, errors, head, transform)
                    for name, delta in variants.items():
                        scores = evaluate(source, delta, wide, prepared, target, floor_square, programs,head)
                        records.append(dict(identity=case.identity, row=row, route=case.route, format=name,
                                            head=head_number, continuation=transform, **scores))
    assert len(records) == 192
    return records, structural, alternatives


def summary(records):
    out = Counter()
    for row in records:
        for method, ranks in row["methods"].items():
            for rank, metrics in ranks.items():
                for divisor, decisions in metrics["decisions"].items():
                    prefix = f"{row['route']}/{row['format']}/{row['continuation']}/{row['head']}/{method}/{rank}/{divisor}"
                    for label, check in decisions.items():
                        if check:
                            out.update([prefix+"/"+label])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    checks = controls()
    rows, structural, alternatives = study()
    assert len(alternatives) == 96
    result = dict(controls=checks, records=rows, counts=summary(rows), structural=structural,
                  alternative_completions=alternatives)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    print(f"Checked {len(rows)} matched output scenarios and {checks} independent controls.",flush=True)


if __name__ == "__main__":
    main()
