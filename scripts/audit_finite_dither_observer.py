"""Independent exact distributions, moment expansion and native-word replay.

No import of the finite-law producer or its numerical implementation. This
checks a declared finite domain, not PRNG independence or neural utility.
"""

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path

import numpy as np

from audit_low_precision_observer import squared_difference
from audit_native_generic_gate import Replay, compare_words, encode, fraction, gamma


def ratio(value):
    value = F(value)
    return [str(value.numerator), str(value.denominator)]


def upper_root(value):
    value = F(value)
    result = np.float32(math.sqrt(float(value)))
    while fraction(result) ** 2 < value:
        result = np.nextafter(result, np.float32(math.inf))
    return result


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def audit_scalar(a, report):
    quotients = (-126, -2, -1, 0, 1, 125)
    assert report['scalar_quotients'] == list(quotients)
    assert a['scalar_codes'].shape == (6, 256, 256)
    scalar_cells = 0
    support = tuple(range(-255, 256, 2))
    for translation, quotient in enumerate(quotients):
        for phase in range(256):
            value = F(quotient) + F(phase, 256)
            errors = []
            for position, u in enumerate(range(-128, 128)):
                # Fractional evaluation is independent of integer // encoding.
                encoded = math.floor(value + F(u, 256) + F(1, 2))
                assert encoded == int(a['scalar_codes'][translation, phase, position])
                errors.append(F(encoded) - value - F(u, 256) - F(1, 512))
                scalar_cells += 1
            assert tuple(sorted(int(v * 512) for v in errors)) == support
            assert sum(errors) == 0
    scalar_variance = sum(F(v, 512) ** 2 for v in support) / 256
    scalar_fourth = sum(F(v, 512) ** 4 for v in support) / 256
    assert scalar_variance == F(256 ** 2 - 1, 12 * 256 ** 2)
    assert scalar_fourth == F(3 * 256 ** 4 - 10 * 256 ** 2 + 7, 240 * 256 ** 4)
    assert scalar_fourth < 3 * scalar_variance ** 2
    return scalar_cells, scalar_variance, scalar_fourth


def audit_tiny(a, report):
    weights = ((1, 2, 1), (-2, 1, 1))
    sources = (((1, -3, 5),), ((1, 0, 0),), ((1, 1, 0), (0, 1, -1)), ((0, 0, 0),))
    signs = tuple(itertools.product((-1, 1), repeat=2))
    dithers = tuple(itertools.product(range(-2, 2), repeat=3))
    error_vectors = tuple(itertools.product((-3, -1, 1, 3), repeat=3))
    for bank, r in enumerate(signs):
        coefficient = [dot([w[i] for w in weights], r) for i in range(3)]
        conditioned = []
        for trial, u in enumerate(dithers):
            # A modular permutation constructs the error before reconstruction.
            error = [3 - 2 * ((c + v + 2) % 4) for c, v in zip(coefficient, u, strict=True)]
            np.testing.assert_array_equal(error, a['tiny_error_half_units'][bank, trial])
            np.testing.assert_array_equal([2 * c + e for c, e in zip(coefficient, error, strict=True)],
                                          a['tiny_reconstruction_half_units'][bank, trial])
            conditioned.append(tuple(error))
        assert Counter(conditioned) == Counter(error_vectors)
    moments = []
    for index, (d, record) in enumerate(zip(sources, report['tiny_cases'], strict=True)):
        assert tuple(tuple(row) for row in record['source']) == d
        actual = []
        alternate = []
        for bank, r in enumerate(signs):
            for trial in range(64):
                value = a['tiny_reconstruction_half_units'][bank, trial]
                actual.append(sum(int(dot(row, value)) ** 2 for row in d))
            ideal = [sum(dot(row, w) * sign for w, sign in zip(weights, r, strict=True)) for row in d]
            for error in error_vectors:
                alternate.append(sum((2 * response + dot(row, error)) ** 2
                                     for row, response in zip(d, ideal, strict=True)))
        np.testing.assert_array_equal(actual, a['tiny_energy_quarter_units'][index])
        assert Counter(actual) == Counter(alternate)
        mean = F(sum(actual), 4 * len(actual))
        second = F(sum(v * v for v in actual), 16 * len(actual))
        target = sum(dot(row, w) ** 2 for row in d for w in weights)
        assert mean == target + F(5, 4) * sum(v * v for row in d for v in row)
        # A separate exact fourth-moment expansion, without sqrt constants.
        columns = [[dot(row, w) for row in d] for w in weights]
        columns += [[4 * row[i] for row in d] for i in range(3)]
        variances = [F(1)] * 2 + [F(5, 64)] * 3
        fourths = [F(1)] * 2 + [F(41, 4096)] * 3
        expansion = mean * mean + 2 * sum(
            variances[i] * variances[j] * dot(left, right) ** 2
            for i, left in enumerate(columns) for j, right in enumerate(columns))
        expansion += sum((fourths[i] - 3 * variances[i] ** 2) * dot(col, col) ** 2
                         for i, col in enumerate(columns))
        assert second == expansion <= 3 * mean * mean
        assert record['enlarged_mean'] == ratio(mean) and record['second_moment'] == ratio(second)
        assert record['target_energy'] == ratio(target)
        assert record['noise_energy'] == ratio(mean - target)
        assert record['minimum_observation_energy'] == ratio(F(min(actual), 4))
        moments.append(dict(target=ratio(target), mean=ratio(mean), second=ratio(second)))
    assert moments[0] == dict(target=ratio(0), mean=ratio(F(175, 4)), second=ratio(F(67837, 16)))
    assert moments[1] == dict(target=ratio(5), mean=ratio(F(25, 4)), second=ratio(F(1297, 16)))
    assert moments[2]['mean'] == ratio(16)
    return moments


def audit_mutations(report):
    mutation = report['mutations']
    nearest = [round(F(1, 2) + F(u, 4)) - F(1, 2) - F(u, 4) - F(1, 8) for u in range(-2, 2)]
    assert [ratio(v) for v in nearest] == mutation['nearest_even_errors']
    assert mutation['nearest_even_bias'] == ratio(sum(nearest) / 4) == ratio(F(-1, 4))
    assert mutation['omitted_center_bias'] == ratio(F(1, 512))
    assert mutation['shared_dither_energy'] == ratio(F(5, 16))
    assert mutation['independent_energy'] == ratio(F(5, 32))
    assert mutation['sign_dependent_scale_variances'] == [ratio(F(5, 64)), ratio(F(5, 16))]
    assert mutation['clipped_bias'] == ratio(F(-3, 4)) and mutation['overload_rejected']
    return 5


def audit_native(a, report):
    # Native fixture: independently derive inputs, coefficients and bank.
    m, k, n = 3, 517, 129
    expected_weight = np.array([[(13 * i + 17 * q) % 255 - 127 for q in range(k)] for i in range(n)], dtype=np.int32)
    expected_weight[:, ::256] = 127
    np.testing.assert_array_equal(expected_weight, a['weight_codes'])
    expected_signs = np.array([[(-1) ** bin((i + 1) & (j + 1)).count('1') for j in range(63)] for i in range(n)])
    np.testing.assert_array_equal(expected_signs, a['signs'])
    coefficient = np.einsum('nj,nk->jk', expected_signs.astype(np.int64), expected_weight.astype(np.int64))
    np.testing.assert_array_equal(coefficient, a['coefficients'])
    derived_bounds = [int(np.abs(expected_weight[:, first:first + 256]).astype(np.int64).sum(axis=0).max()) for first in range(0, k, 256)]
    shifts = [next(t for t in range(9) if 126 * 2 ** t >= bound) for bound in derived_bounds]
    np.testing.assert_array_equal(derived_bounds, a['weight_l1_bounds'])
    np.testing.assert_array_equal(shifts, a['fixed_shifts'])
    dither = np.array([[((j * k + q) % 256) - 128 for q in range(k)] for j in range(63)], dtype=np.int32)
    np.testing.assert_array_equal(dither, a['dither'])
    expected_bank = np.zeros((128, k), dtype=np.int32)
    for g, first in enumerate(range(0, k, 256)):
        q = np.floor(coefficient[:, first:first + 256].astype(float) / 2 ** shifts[g] +
                     dither[:, first:first + 256].astype(float) / 256 + .5)
        expected_bank[:63, first:first + 256] = q.astype(np.int32)
    expected_bank[63:126] = dither
    expected_bank[126] = 1
    np.testing.assert_array_equal(expected_bank, a['packed_bank'])
    source = np.array([[(row * k + q) * 7 % 129 - 64 for q in range(k)] for row in range(m)], dtype=np.int32)
    np.testing.assert_array_equal(source, a['source_codes'])
    sx = np.array([[-6, -5, -8], [-15, -12, -9], [2, -4, -16]])
    sb = np.array([-8, -6, -10]) + shifts
    np.testing.assert_array_equal(sx, a['source_exponents'])
    np.testing.assert_array_equal(np.array([-8, -6, -10]), a['weight_exponents'])
    np.testing.assert_array_equal(sb, a['bank_exponents'])
    tiles = [np.zeros((m, 128), dtype=np.float32)]
    for g, first in enumerate(range(0, k, 256)):
        partial = np.zeros((m, 128), dtype=np.int64)
        for column in range(first, min(first + 256, k)):
            partial += source[:, column, None].astype(np.int64) * expected_bank[None, :, column]
        assert np.abs(partial).max() <= 2 ** 21
        tiles.append(np.ldexp(partial.astype(np.float32), sx[:, g, None] + sb[g]))
    frame = np.add.accumulate(np.stack(tiles), axis=0, dtype=np.float32)[-1]
    count_words = compare_words(frame, a['native_frame'])
    second = np.divide(frame[:, 63:126], np.float32(256), dtype=np.float32)
    center = np.divide(frame[:, 126:127], np.float32(512), dtype=np.float32)
    observation = np.subtract(np.subtract(frame[:, :63], second, dtype=np.float32), center, dtype=np.float32)
    count_words += compare_words(observation, a['native_observation'])
    # Exact common-lattice oracle avoids a floating subtraction of references.
    qx, qb = int(sx.min()), int(sb.min())
    xi = np.empty((m, k), dtype=np.int64)
    bi = np.empty((128, k), dtype=np.int64)
    for g, first in enumerate(range(0, k, 256)):
        xi[:, first:first + 256] = source[:, first:first + 256].astype(np.int64) << (sx[:, g, None] - qx)
        bi[:, first:first + 256] = expected_bank[:, first:first + 256].astype(np.int64) << (sb[g] - qb)
    assert int(np.abs(xi).max()) * int(np.abs(bi).max()) * k * 515 < 2 ** 62
    exact = xi @ bi.T
    assembled_numerator = 512 * exact[:, :63] - 2 * exact[:, 63:126] - exact[:, 126:127]
    error = squared_difference(observation, assembled_numerator, qx + qb - 9)
    assert 0 < error <= fraction(a['arithmetic_radius']) ** 2
    model = Replay()
    total = np.float32(0)
    for g, first in enumerate(range(0, k, 256)):
        code = expected_bank[:, first:first + 256].astype(np.int64)
        truth = F(int(np.square(code).sum())) * F(2) ** (2 * int(sb[g]))
        norm = a['prepared_block_norms'][g]
        assert fraction(norm) ** 2 >= truth
        maximum = np.ldexp(np.full(m, 64., dtype=np.float32), sx[:, g])
        bound = model.primitive('mul', model.norm(maximum)[1], upper_root(min(256, k - first)))
        total = model.primitive('add', total, model.primitive('mul', bound, norm))
        model.work['prepared_block_norm_read_bytes'] += 4
        model.work['scale'] += m
    transform = fraction(upper_root(1 + F(1, 2 ** 16) + F(63, 2 ** 18)))
    assembly = 1 + F(1, 256) + fraction(upper_root(63)) / 512
    factor = encode(transform * gamma(3) + gamma(2) * assembly * (1 + gamma(3)))
    radius = model.primitive('mul', factor, total)
    count_words += compare_words(np.array(radius), a['arithmetic_radius'])
    assert dict(model.work) == report['native']['native_radius_work']
    native = report['native']
    expected_costs = dict(directions=63, valid_columns=127, physical_columns=128, partial_k_last=5,
        new_dither_bytes_per_bank=63 * k, prepared_coefficient_issues=63 * 2 * 5,
        observer_issues=9, lhs_bytes=2304, fp32_return_bytes=4608,
        padded_rhs_program_bytes=196608, assembly_subtractions=378, assembly_pot_scales=192)
    assert all(native[key] == value for key, value in expected_costs.items())
    return count_words, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    path = args.directory / 'report.json'
    report = json.loads(path.read_text())
    assert report['status'] == 'complete' and report['no_downloads']
    stats = args.directory / report['statistics']
    assert sha256(stats.read_bytes()).hexdigest() == report['statistics_sha256']
    with np.load(stats, allow_pickle=False) as archive:
        a = {name: archive[name] for name in archive.files}
    scalar_cells, scalar_variance, scalar_fourth = audit_scalar(a, report)
    moments = audit_tiny(a, report)
    audit_mutations(report)
    count_words, error = audit_native(a, report)
    assert report['complete_tiny_joint_states'] == 1024 and scalar_cells == 393216
    audit = dict(status='passed', scalar_cells=scalar_cells, unique_phase_cells=65536,
        complete_tiny_joint_states=1024, conditional_joint_error_histograms=4,
        fourth_moment_expansions=4, mutation_witnesses=5, native_words=count_words,
        exact_native_error_squared=ratio(error), scalar_variance=ratio(scalar_variance),
        scalar_fourth_moment=ratio(scalar_fourth), tiny_moments=moments,
        native_radius_and_costs_independently_replayed=True,
        report_sha256=sha256(path.read_bytes()).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        limitation='Finite specified domains and declared IEEE arithmetic only; no native RNG, chip timing/energy, neural utility or novelty proof')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({key: value for key, value in audit.items() if key != 'tiny_moments'}), flush=True)


if __name__ == '__main__':
    main()
