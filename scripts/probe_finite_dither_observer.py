"""Exhaustive digital-law and packed-native diagnostic, without parameters.

Constructed finite domains validate conventions and declared arithmetic only.
No neural model, population reliability, chip timing or energy is measured.
"""

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import itertools
from pathlib import Path

import numpy as np

from experiment_evidence import save_report, source_provenance
from finite_dither_law import coefficient_code, decoded, normalized_moments, phase_code
from finite_dither_native import arithmetic_radius, assemble, fixed_shifts, pack_bank, packed_product
from native_scalar_gate import ScalarModel


ROOT = Path(__file__).resolve().parents[1]
QUOTIENTS = (-126, -2, -1, 0, 1, 125)
TINY_WEIGHT = ((1, 2, 1), (-2, 1, 1))
TINY_SOURCES = (((1, -3, 5),), ((1, 0, 0),), ((1, 1, 0), (0, 1, -1)), ((0, 0, 0),))


def ratio(value):
    value = F(value)
    return [str(value.numerator), str(value.denominator)]


def scalar_cells():
    codes = np.empty((len(QUOTIENTS), 256, 256), dtype=np.int16)
    summaries = []
    expected = Counter(range(-255, 256, 2))
    for translation, quotient in enumerate(QUOTIENTS):
        for phase in range(256):
            a = quotient * 256 + phase
            errors = []
            for position, u in enumerate(range(-128, 128)):
                q = phase_code(a, u)
                codes[translation, phase, position] = q
                errors.append(512 * q - 2 * a - 2 * u - 1)
            assert Counter(errors) == expected
            assert sum(errors) == 0
        summaries.append(dict(quotient=quotient, phases=256, cells=65536,
                              complete_centered_histograms=True))
    return codes, summaries


def tiny_joint():
    signs = list(itertools.product((-1, 1), repeat=2))
    dithers = list(itertools.product(range(-2, 2), repeat=3))
    reconstructed, errors = [], []
    for r in signs:
        coefficient = [sum(w[i] * sign for w, sign in zip(TINY_WEIGHT, r, strict=True)) for i in range(3)]
        one_reconstruction, one_error = [], []
        for u in dithers:
            values = [decoded(coefficient_code(c, 2, d, 4), d, 4, 4)
                      for c, d in zip(coefficient, u, strict=True)]
            half_units = [int(2 * value) for value in values]
            assert all(F(v, 2) == value for v, value in zip(half_units, values, strict=True))
            one_reconstruction.append(half_units)
            one_error.append([v - 2 * c for v, c in zip(half_units, coefficient, strict=True)])
        reconstructed.append(one_reconstruction)
        errors.append(one_error)
    energy_units, records = [], []
    for d in TINY_SOURCES:
        energies = [sum(sum(x * value for x, value in zip(row, v, strict=True)) ** 2 for row in d)
                    for bank in reconstructed for v in bank]
        mean = F(sum(energies), 4 * len(energies))
        second = F(sum(v * v for v in energies), 16 * len(energies))
        target = sum(sum(x * w for x, w in zip(row, weight, strict=True)) ** 2
                     for row in d for weight in TINY_WEIGHT)
        noise = 16 * normalized_moments(4)[0] * sum(x * x for row in d for x in row)
        assert mean == target + noise and second <= 3 * mean * mean
        records.append(dict(source=d, states=len(energies), target_energy=ratio(target),
            enlarged_mean=ratio(mean), second_moment=ratio(second), noise_energy=ratio(noise),
            minimum_observation_energy=ratio(F(min(energies), 4))))
        energy_units.append(energies)
    return np.array(reconstructed, dtype=np.int16), np.array(errors, dtype=np.int16), np.array(energy_units, dtype=np.int64), records


def mutation_witnesses():
    rne = [round(F(1, 2) + F(u, 4)) - F(1, 2) - F(u, 4) - F(1, 8) for u in range(-2, 2)]
    assert rne == [F(-1, 8), F(-3, 8), F(-5, 8), F(1, 8)]
    no_center = [F(phase_code(0, u)) - F(u, 256) for u in range(-128, 128)]
    base = [decoded(phase_code(0, u, 4), u, 1, 4) for u in range(-2, 2)]
    shared = sum((2 * v) ** 2 for v in base) / 4
    independent = 2 * normalized_moments(4)[0]
    conditioned = [sum((scale * v) ** 2 for v in base) / 4 for scale in (1, 2)]
    clipped = []
    for u in range(-2, 2):
        q = min(127, (511 + u + 2) // 4)
        clipped.append(F(q) - F(511, 4) - F(u, 4) - F(1, 8))
    try:
        coefficient_code(511, 2, 1, 4)
    except ValueError:
        rejected = True
    else:
        rejected = False
    assert rejected and shared != independent and conditioned[0] != conditioned[1]
    return dict(nearest_even_errors=[ratio(v) for v in rne], nearest_even_bias=ratio(sum(rne) / 4),
        omitted_center_bias=ratio(sum(no_center) / 256), shared_dither_energy=ratio(shared),
        independent_energy=ratio(independent), sign_dependent_scale_variances=[ratio(v) for v in conditioned],
        clipped_bias=ratio(sum(clipped) / 4), overload_rejected=rejected)


def native_fixture():
    m, k, n = 3, 517, 129
    rows = np.arange(n)[:, None]
    columns = np.arange(k)[None, :]
    weights = ((13 * rows + 17 * columns) % 255 - 127).astype(np.int32)
    weights[:, ::256] = 127
    shifts, l1 = fixed_shifts(weights)
    signs = np.array([[1 - 2 * (int((i + 1) & (j + 1)).bit_count() % 2)
                       for j in range(63)] for i in range(n)], dtype=np.int32)
    coefficients = (signs.T.astype(np.int64) @ weights).astype(np.int32)
    dither = (np.arange(63 * k).reshape(63, k) % 256 - 128).astype(np.int32)
    bank = pack_bank(coefficients, shifts, dither)
    d = (np.arange(m * k).reshape(m, k) * 7 % 129 - 64).astype(np.int32)
    source_exponents = np.array([[-6, -5, -8], [-15, -12, -9], [2, -4, -16]], dtype=np.int32)
    weight_exponents = np.array([-8, -6, -10], dtype=np.int32)
    bank_exponents = weight_exponents + shifts
    frame = packed_product(d, source_exponents, bank, bank_exponents)
    observation = assemble(frame)
    model = ScalarModel()
    radius, norms = arithmetic_radius(source_exponents, bank, bank_exponents, model)
    arrays = dict(weight_codes=weights, signs=signs, dither=dither, coefficients=coefficients,
        fixed_shifts=shifts, weight_l1_bounds=l1, packed_bank=bank, source_codes=d,
        source_exponents=source_exponents, weight_exponents=weight_exponents,
        bank_exponents=bank_exponents, native_frame=frame, native_observation=observation,
        arithmetic_radius=radius, prepared_block_norms=norms)
    groups = (k + 255) // 256
    record = dict(shape=[m, k, n], fixed_shift_source='Fixed weight-column L1 bounds, before signs',
        directions=63, valid_columns=127, physical_columns=128, partial_k_last=k % 256,
        new_dither_bytes_per_bank=63 * k, prepared_coefficient_issues=63 * ((n + 127) // 128) * ((k + 127) // 128),
        observer_issues=m * groups, lhs_bytes=m * groups * 256, fp32_return_bytes=m * groups * 512,
        padded_rhs_program_bytes=2 * groups * 256 * 128,
        assembly_subtractions=m * 63 * 2, assembly_pot_scales=m * (63 + 1),
        native_radius_work=dict(model.work), fixture_signs_and_dither_are_not_iid_trials=True,
        scope='Constructed word/radius fixture; preparation not free and no whole-call amortization assumed')
    return arrays, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    provenance = source_provenance(ROOT, (Path(__file__).name, 'finite_dither_law.py',
        'finite_dither_native.py', 'native_scalar_gate.py', 'native_receiving_kernels.py',
        'experiment_evidence.py', 'array_evidence_audit.py'))
    args.output.mkdir(parents=True, exist_ok=False)
    cells, cell_records = scalar_cells()
    recon, errors, energies, moment_records = tiny_joint()
    native, native_record = native_fixture()
    path = args.output / 'finite-domain.npz'
    np.savez_compressed(path, scalar_codes=cells, tiny_reconstruction_half_units=recon,
                        tiny_error_half_units=errors, tiny_energy_quarter_units=energies, **native)
    report = dict(status='complete', scope=__doc__, **provenance,
        unique_phase_cells=65536, translated_scalar_cells=int(cells.size), scalar_quotients=QUOTIENTS,
        scalar_cases=cell_records, tiny_weight=TINY_WEIGHT, tiny_cases=moment_records,
        complete_tiny_joint_states=1024, mutations=mutation_witnesses(), native=native_record,
        no_downloads=True, no_runtime_extra_full_receiving_gemm=True,
        native_rng_network_quality_schedule_energy_or_novelty_validated=False,
        statistics=path.name, statistics_sha256=sha256(path.read_bytes()).hexdigest())
    save_report(args.output / 'report.json', report)
    print({key: report[key] for key in ('unique_phase_cells', 'translated_scalar_cells', 'complete_tiny_joint_states')}, flush=True)


if __name__ == '__main__':
    main()
