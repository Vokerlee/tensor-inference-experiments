"""Exact small Fourier/crop contracts; no GPU, neural model or timing claim.

The full-transform Parseval identity does not supply a relative error bound
on a cropped convolution output. All arithmetic here uses rational Gaussian
numbers; this is a constructed algebraic diagnostic, not native FFT emulation.
"""

import argparse
from fractions import Fraction
import itertools
import json
from pathlib import Path

from experiment_evidence import source_provenance


ROOT = Path(__file__).resolve().parents[1]
ZERO = (Fraction(0), Fraction(0))
ROOTS = ((1, 0), (0, -1), (-1, 0), (0, 1))


def add(left, right):
    return left[0] + right[0], left[1] + right[1]


def multiply(left, right):
    return left[0] * right[0] - left[1] * right[1], left[0] * right[1] + left[1] * right[0]


def norm_squared(values):
    return sum((real * real + imaginary * imaginary for real, imaginary in values), Fraction(0))


def transform(values, *, inverse=False):
    assert len(values) == 4
    output = []
    for k in range(4):
        value = ZERO
        for n in range(4):
            value = add(value, multiply(values[n], ROOTS[((-1 if inverse else 1) * k * n) % 4]))
        output.append(tuple(part / 4 for part in value) if inverse else value)
    return output


def signal(values):
    return [(Fraction(value), Fraction(0)) for value in values]


def fixture(left, right, retained):
    lhs = signal([*left, 0, 0])
    rhs = signal([*right, 0, 0])
    spectrum = [multiply(a, b) for a, b in zip(transform(lhs), transform(rhs), strict=True)]
    actual = transform(spectrum, inverse=True)
    direct = signal([left[0] * right[0], left[0] * right[1] + left[1] * right[0], left[1] * right[1], 0])
    assert actual == direct
    approximate_spectrum = [value if index in retained else ZERO for index, value in enumerate(spectrum)]
    approximate = transform(approximate_spectrum, inverse=True)
    residual = [add(a, (-b[0], -b[1])) for a, b in zip(actual, approximate, strict=True)]
    kept = norm_squared(approximate_spectrum) / 4
    omitted = norm_squared([value if index not in retained else ZERO for index, value in enumerate(spectrum)]) / 4
    assert norm_squared(actual) == kept + omitted
    assert norm_squared(residual) == omitted
    assert all(value[1] == 0 for value in approximate)
    valid = actual[1][0]
    valid_approximate = approximate[1][0]
    return dict(left=list(left), right=list(right), retained=sorted(retained),
                full_output=[value[0] for value in actual],
                partial_output=[value[0] for value in approximate],
                retained_energy=kept, omitted_energy=omitted,
                full_relative_error_squared=None if kept + omitted == 0 else omitted / (kept + omitted),
                valid_output=valid, valid_approximation=valid_approximate,
                valid_relative_error_squared=None if valid == 0 else ((valid_approximate - valid) / valid) ** 2)


def serializable(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, 'experiment_evidence.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    masks = [set().union(*(group for bit, group in zip(bits, ({0}, {2}, {1, 3}), strict=True) if bit))
             for bits in itertools.product((False, True), repeat=3)]
    values = (Fraction(-1), Fraction(0), Fraction(1), Fraction(1, 256))
    records = [fixture(pair[:2], pair[2:], mask)
               for pair in itertools.product(values, repeat=4) for mask in masks]
    guard_records = []
    for epsilon in (Fraction(1, 100), Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
        admitted = invalid_full_admissions = 0
        for record in records:
            bound = record['omitted_energy']
            approximate_energy = record['valid_approximation'] ** 2
            accepted = bound <= (epsilon / (1 + epsilon)) ** 2 * approximate_energy
            full_accepted = bound <= epsilon ** 2 * (record['retained_energy'] + bound)
            actual_error = record['valid_relative_error_squared']
            valid = actual_error <= epsilon ** 2 if actual_error is not None else record['valid_approximation'] == 0
            if accepted:
                assert valid
                admitted += 1
            if full_accepted and not valid:
                invalid_full_admissions += 1
        guard_records.append(dict(relative_budget=epsilon, decisions=len(records),
                                  crop_guard_admissions=admitted,
                                  crop_guard_invalid_admissions=0,
                                  invalid_full_norm_admissions=invalid_full_admissions))
    witness = fixture((Fraction(1), Fraction(0)), (Fraction(255, 256), Fraction(1, 256)), {0})
    assert witness['full_relative_error_squared'] < Fraction(81, 100)
    assert witness['valid_relative_error_squared'] == 63 ** 2
    assert witness['valid_output'] == Fraction(1, 256)
    assert witness['valid_approximation'] == Fraction(1, 4)
    input_spectrum = signal((1, 0, Fraction(1, 256), 0))
    weight_spectrum = signal((1, 0, 65536, 0))
    output_spectrum = [multiply(a, b) for a, b in zip(input_spectrum, weight_spectrum, strict=True)]
    retained_input = [input_spectrum[0], ZERO, ZERO, ZERO]
    retained_output = [output_spectrum[0], ZERO, ZERO, ZERO]
    true_output = transform(output_spectrum, inverse=True)
    partial_output = transform(retained_output, inverse=True)
    error = [add(a, (-b[0], -b[1])) for a, b in zip(true_output, partial_output, strict=True)]
    input_retention = norm_squared(retained_input) / norm_squared(input_spectrum)
    output_relative_squared = norm_squared(error) / norm_squared(true_output)
    assert input_retention == output_relative_squared == Fraction(65536, 65537)
    assert input_retention > Fraction(999, 1000)
    assert output_relative_squared > Fraction(999, 1000)
    # Two real self-conjugate bins: X0=1, X2=1/256; W0=1, W2=65536.
    risk_witness = dict(input_spectrum=['1', '0', '1/256', '0'],
                        weight_spectrum=['1', '0', '65536', '0'], retained=[0],
                        retained_input_energy_fraction=input_retention,
                        output_relative_error_squared=output_relative_squared)
    report = dict(status='complete', **provenance,
                  scope='exact constructed length-4 linear convolution; valid output is index 1; no finite hardware or network guarantee',
                  fixtures=len(records), masks=len(masks), records=records,
                  guard_checks=guard_records,
                  crop_counterexample=witness, receiving_weight_counterexample=risk_witness,
                  limitations=['Full-output orthogonality does not persist after crop',
                               'Input spectral energy is not receiving output error or hardware energy',
                               'No online controller, finite-FFT error enclosure, neural quality, target timing or energy result',
                               'Textbook identities/counterexamples are supporting evidence, not a main novelty claim'])
    (args.output / 'report.json').write_text(json.dumps(serializable(report), indent=2) + '\n')
    print(json.dumps(dict(status='complete', exact_fixtures=len(records),
                          full_error_budget='9/10', cropped_relative_error='63')))


if __name__ == '__main__':
    main()
