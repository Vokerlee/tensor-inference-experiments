"""Finite receiving kernels and paid scalar control on eight frozen groups.

Four bounded weight intervals only; no model, capture or new sign bank. This
specifies arithmetic and cost scenarios, not custom-device or task accuracy.
"""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor, download_cases
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from native_receiving_kernels import (high_product, low_product, source_codes,
    reconstructed_source, receiving_radius, observation_radius)
from native_scalar_gate import ScalarModel, calibration, rational
from norm_probe_sampling import candidate
from paired_probe_native import prepare, encode
from probe_bank_preparation import preparation_profiles
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-11-paired-probe-sampling',
           '2026-12-11-exact-residual-observation', '2026-12-12-protected-residual-screen')
BUDGETS = (Fraction(1, 200), Fraction(1, 100), Fraction(1, 50), Fraction(1, 20))
OPERATIONS = ('add', 'mul', 'div', 'sqrt', 'ulp_step', 'compare')


def load_arrays(archive, record):
    raw = archive.read(record['statistics'])
    assert sha256(raw).hexdigest() == record['statistics_sha256']
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def resource_prices(shape, full_rows, accepted):
    m, k, n = shape
    kh, kl, panels = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
    groups = (full_rows or m) // m
    base_issues = m * kh * panels
    bh, bl, bank = 2 * kh * 128 * panels * 128, 2 * kl * 256 * panels * 128, 2 * kh * 128 * 128
    issues, programs, enabled = [], [], []
    for profile in preparation_profiles(shape, full_rows):
        base = kl / kh + 1 / panels + profile['preparation_fraction']
        on = base < 1
        issues.append(np.where(accepted, base, 1 + base) if on else np.ones(accepted.shape))
        lower = (np.where(accepted, bl - bh, bl) + bank) / groups
        upper = np.full(accepted.shape, (bl + bank) / groups) if groups > 1 else lower
        programs.append(np.stack((lower, upper), axis=-1) + profile['additional_program_bytes_per_group'] if on
                        else np.zeros(accepted.shape + (2,)))
        enabled.append(on)
    return np.stack(issues), np.stack(programs), np.array(enabled), base_issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    scripts = (Path(__file__).name, 'native_scalar_gate.py', 'native_receiving_kernels.py',
        'paired_probe_native.py', 'probe_bank_preparation.py', 'probe_norm_probe_sampling.py',
        'bounded_remote_parameters.py', 'full_operator_geometry.py', 'experiment_evidence.py',
        'array_evidence_audit.py', 'norm_probe_sampling.py', 'probe_receiver_witness_headroom.py')
    provenance = source_provenance(ROOT, scripts)
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    iz, pz, dz, bz = [z for _, z in parents]
    inputs = parents[0][0]
    paired, direct, previous = [json.loads(z.read('report.json')) for z in (pz, dz, bz)]
    parameters = download_cases(inputs['weight_selection'], args.transient_cache)
    assert parameters == paired['parameters']
    report = dict(status='running', scope=__doc__, **provenance, parameters=parameters,
        parents={name: manifest['capsule_sha256'] for name, (manifest, _) in zip(PARENTS, parents, strict=True)},
        cases=[], budgets=[str(eps) for eps in BUDGETS], count=63, banks=16,
        arithmetic='IEEE normal FP32; BF16/K128 HIGH, INT32 A8/K256 LOW, ordered FP32 tile merges',
        int8_k256_is_proposed_hardware_mode=True, custom_device_equivalence=False,
        risk='Conditional iid Rademacher model; PCG64 diagnostics do not certify its native implementation',
        low_candidate_paid_before_gate=True, extra_runtime_full_reference_gemm=False,
        full_network_quality_energy_or_schedule_validated=False,
        scalar_cost_scope='Unfused primitive counts and materialized reduction traffic; no free vector hardware assumed')
    cache, family_issue, family_program, family_work = {}, [], [], []
    for spec, p, d, previous_case in zip(inputs['cases'], paired['cases'], direct['cases'], previous['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert p['index'] == d['index'] == previous_case['index'] == index
        source = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False))
        if wi not in cache:
            ws = inputs['weight_selection']['cases'][wi]
            original = cached_tensor(args.transient_cache, ws, parameters['cases'][wi], 'weight')
            cache[wi] = reconstruct_w8(original.reshape(original.shape[0], -1))
        weight, we = cache[wi]
        assert array_identity(weight) == p['fixed_weight_identity']
        codes, se = source_codes(source)
        q = reconstructed_source(codes, se)
        # Bind the new native quantizer to the exact candidate used by the
        # retained residual observations; this is an offline provenance check.
        np.testing.assert_array_equal(q.astype(float), candidate(source.astype(float)))
        weight_codes = np.ldexp(weight, -np.repeat(we, 256)[:weight.shape[1]]).astype(np.int32)
        high, low = high_product(source, weight), low_product(codes, se, weight_codes, we)
        common = ScalarModel()
        rho, bridge = receiving_radius(source, q, weight_codes, we, common)
        zlow, zhigh = common.norm(low)
        old_direct = load_arrays(dz, d)
        observations = old_direct['direct_error_observations'][0]
        assert observations.shape == (16, len(source), 63) and old_direct['direct_modes'][0] == 0
        rng = np.random.Generator(np.random.PCG64(1712000 + 100 * index))
        signs = 2 * rng.integers(0, 2, (16, 127, len(weight)), dtype=np.int8)[:, :63] - 1
        coefficient, checked_codes, _ = prepare(weight, we, signs)
        np.testing.assert_array_equal(checked_codes, weight_codes)
        digits = encode(coefficient, 2)
        magnitude = sum(np.abs(digits[h].astype(np.int64)) * 256 ** h for h in range(2)).reshape(16, 63, source.shape[1])
        maxima = np.stack([magnitude[:, :, first:first + 256].max(axis=(1, 2))
                           for first in range(0, source.shape[1], 256)], axis=1)
        tables = [calibration(63, 100), calibration(63, 100 * p['union_groups'])]
        accepted = np.zeros((2, 4, 16), dtype=bool)
        lhs, rhs = np.zeros((2, 4, 16), dtype=np.float32), np.zeros((2, 4, 16), dtype=np.float32)
        opcount = np.zeros((2, 4, 16), dtype=np.int64)
        radii, bank_work, gate_work, bound_rows = [], [], [], []
        for bank in range(16):
            observer = ScalarModel()
            allowance, rows = observation_radius(se, we, maxima[bank], source.shape[1], observer)
            radii.append(allowance); bound_rows.append(rows); bank_work.append(dict(observer.work))
            exact = d['rational_direct_allowances'][0][1][bank]
            assert rational(allowance) ** 2 >= 63 * Fraction(int(exact[0]), int(exact[1]))
            one_bank = []
            for scope in range(2):
                one_scope = []
                for b, tolerance in enumerate(BUDGETS):
                    scalar = ScalarModel()
                    accepted[scope, b, bank], lhs[scope, b, bank], rhs[scope, b, bank] = scalar.gate(
                        observations[bank], allowance, rho, zlow, tables[scope], tolerance)
                    work = Counter(common.work) + observer.work + scalar.work
                    opcount[scope, b, bank] = sum(work[k] for k in OPERATIONS)
                    one_scope.append(dict(scalar.work))
                one_bank.append(one_scope)
            gate_work.append(one_bank)
        issue, program, enabled, baseline = resource_prices(p['matrix_shape'], p['full_invocation_rows'], accepted)
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, high_output=high, low_output=low,
            observation_radius=np.array(radii), observation_row_bounds=np.stack(bound_rows),
            kernel_radius=rho, low_norm_bounds=np.array([zlow, zhigh]),
            accepted=accepted, served_low=accepted[None] & enabled[:, None, None, None],
            gate_lhs=lhs, gate_rhs=rhs, issue_cost=issue, extra_program_bytes=program,
            scalar_primitive_operations=opcount, enabled=enabled, observation_digit_maxima=maxima)
        record = dict(index=index, network=spec['family'], shape=p['matrix_shape'],
            full_rows=p['full_invocation_rows'], union_groups=p['union_groups'],
            fixed_weight_identity=p['fixed_weight_identity'], tables=tables, receiving_bridge=bridge,
            native_candidate_identity=array_identity(q), retained_quantizer_matches_exactly=True,
            common_work=dict(common.work), bank_work=bank_work, gate_work=gate_work,
            baseline_issues=baseline, primary_admissions=int(accepted[1, 3].sum()),
            primary_issue=issue[:, 1, 3].mean(axis=-1).tolist(),
            previous_primary_admissions=int(load_arrays(bz, previous_case)['accepted'][0, 1, 3].sum()),
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest())
        report['cases'].append(record)
        if spec['family'] == 'sana':
            family_issue.append(issue); family_program.append(program)
            family_work.append(opcount / baseline)
        save_report(args.output / 'report.json', report)
        print(json.dumps({k: record[k] for k in ('index', 'primary_admissions', 'previous_primary_admissions', 'primary_issue')}), flush=True)
    mean_issue = np.stack(family_issue).mean(axis=(0, -1))
    mean_program = np.stack(family_program).mean(axis=(0, -2))
    mean_work = np.stack(family_work).mean(axis=(0, -1))
    report['sana_controls'] = dict(
        issue=mean_issue.tolist(), primitive_operations_per_high_issue=mean_work.tolist(),
        primary_issue=mean_issue[:, 1, 3].tolist(),
        programming=[dict(price=w, prices=(mean_issue[..., None] +
            w * mean_program / (16 * 23 * 9 * 256)).tolist()) for w in (0., .1, 1.)],
        serialized_uniform_128_lane_cost=(mean_issue + mean_work[None] / 128).tolist(),
        vector_scope='Uniform one-cycle primitive lanes, serialized with array; sqrt/div/ulp actual costs, overlap and fusion require a separate schedule',
        population_scope='Six saved 16-row groups only; no replication of the other 63 groups or final-task inference')
    report['status'] = 'complete'
    for _, archive in parents:
        archive.close()
    save_report(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
