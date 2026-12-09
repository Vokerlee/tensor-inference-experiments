"""Independently replay rational crop evidence without importing the producer."""

from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import zipfile


COSINE = ((1, 1, 1, 1), (1, 0, -1, 0), (1, -1, 1, -1), (1, 0, -1, 0))
SINE = ((0, 0, 0, 0), (0, 1, 0, -1), (0, 0, 0, 0), (0, -1, 0, 1))


def squared(values):
    return sum((value * value for value in values), F(0))


def verify_record(record):
    a, b = [F(value) for value in record['left']], [F(value) for value in record['right']]
    y = (a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[1] * b[1], F(0))
    spectrum = ((sum(y), F(0)), (y[0] - y[2], y[3] - y[1]),
                (y[0] - y[1] + y[2] - y[3], F(0)), (y[0] - y[2], y[1] - y[3]))
    mask = set(record['retained'])
    assert mask.issubset({0, 1, 2, 3}) and ((1 in mask) == (3 in mask))
    partial = tuple(sum((spectrum[k][0] * COSINE[j][k] - spectrum[k][1] * SINE[j][k]
                         for k in mask), F(0)) / 4 for j in range(4))
    residual = tuple(y[j] - partial[j] for j in range(4))
    retained, omitted = squared(partial), squared(residual)
    assert retained + omitted == squared(y)
    assert retained == sum((squared(spectrum[k]) for k in mask), F(0)) / 4
    assert list(map(F, record['full_output'])) == list(y)
    assert list(map(F, record['partial_output'])) == list(partial)
    for key, value in (('retained_energy', retained), ('omitted_energy', omitted),
                       ('valid_output', y[1]), ('valid_approximation', partial[1])):
        assert F(record[key]) == value
    full = None if squared(y) == 0 else omitted / squared(y)
    cropped = None if y[1] == 0 else ((partial[1] - y[1]) / y[1]) ** 2
    for key, value in (('full_relative_error_squared', full), ('valid_relative_error_squared', cropped)):
        assert (None if record[key] is None else F(record[key])) == value
    return retained, omitted, y[1], partial[1], cropped


def audit():
    folder = Path(__file__).resolve().parent
    manifest = json.loads((folder / 'manifest.json').read_text())
    capsule = folder / 'evidence.zip'
    assert hashlib.sha256(capsule.read_bytes()).hexdigest() == manifest['capsule_sha256']
    with zipfile.ZipFile(capsule) as archive:
        assert set(archive.namelist()) == set(manifest['members'])
        assert len(archive.namelist()) == len(set(archive.namelist()))
        for name, metadata in manifest['members'].items():
            value = archive.read(name)
            assert len(value) == metadata['bytes'] and hashlib.sha256(value).hexdigest() == metadata['sha256']
        reports = [json.loads(archive.read('runs/' + name + '/report.json')) for name in ('initial', 'guard')]
        assert all(report['status'] == 'complete' and report['fixtures'] == 2048 for report in reports)
        assert [F(row['relative_budget']) for row in reports[1]['guard_checks']] == [F(1, 100), F(1, 10), F(1, 2), F(9, 10)]
        assert reports[0]['records'] == reports[1]['records']
        expected = itertools.product((F(-1), F(0), F(1), F(1, 256)), repeat=4)
        for index, pair in enumerate(expected):
            for offset, bits in enumerate(itertools.product((False, True), repeat=3)):
                row = reports[1]['records'][8 * index + offset]
                assert list(map(F, row['left'] + row['right'])) == list(pair)
                mask = set().union(*(group for bit, group in zip(bits, ({0}, {2}, {1, 3}), strict=True) if bit))
                assert row['retained'] == sorted(mask)
        checked = [verify_record(row) for row in reports[1]['records']]
        assert len(checked) == 2048
        counters = []
        for source in reports[1]['guard_checks']:
            eps = F(source['relative_budget'])
            accepted = rejected_by_crop = inexact = feasible_inexact = 0
            for kept, bound, actual, partial, relative in checked:
                valid = relative <= eps * eps if relative is not None else partial == 0
                decision = bound * (1 + eps) ** 2 <= eps * eps * partial * partial
                accepted += decision
                inexact += decision and bound > 0
                feasible_inexact += valid and bound > 0
                rejected_by_crop += (bound <= eps * eps * (kept + bound)) and not valid
                assert not decision or valid
            assert source['decisions'] == 2048 and source['crop_guard_admissions'] == accepted
            assert source['crop_guard_invalid_admissions'] == 0
            assert source['invalid_full_norm_admissions'] == rejected_by_crop
            counters.append(dict(relative_budget=str(eps), admissions=accepted, admitted_inexact=inexact,
                                 actually_feasible_inexact=feasible_inexact, invalid_full_norm_admissions=rejected_by_crop))
        witness = verify_record(reports[1]['crop_counterexample'])
        assert witness[-1] == 3969
        other = reports[1]['receiving_weight_counterexample']
        x, w = list(map(F, other['input_spectrum'])), list(map(F, other['weight_spectrum']))
        products = [a * b for a, b in zip(x, w, strict=True)]
        assert F(other['retained_input_energy_fraction']) == x[0] ** 2 / squared(x)
        assert F(other['output_relative_error_squared']) == squared(products[1:]) / squared(products)
    result = dict(status='complete', fixtures=2048, decisions=8192, guards=counters,
                  producer_free=True, exact_fraction_arithmetic=True)
    print(json.dumps(result))


if __name__ == '__main__':
    audit()
