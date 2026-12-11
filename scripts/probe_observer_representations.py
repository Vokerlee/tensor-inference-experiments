"""Frozen eight-group comparison of exact byte planes and finite dither.

Four bounded remote weight intervals, no model execution or new sign bank.
Store cost components rather than claiming that issue counts measure energy.
"""

import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from bounded_remote_parameters import cached_tensor, download_cases
from experiment_evidence import source_provenance, save_report
from finite_dither_native import fixed_shifts
from full_operator_geometry import reconstruct_w8
from low_precision_observer import source_metadata
from native_receiving_kernels import reconstructed_source, source_codes
from native_scalar_gate import ScalarModel, calibration
from observer_representations import KINDS, encode_source, observe, prepare_bank, primitive_count, resource_prices
from paired_probe_native import prepare
from probe_bank_preparation import preparation_profiles
from probe_native_generic_gate import BUDGETS, load_arrays
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-11-paired-probe-sampling', '2026-12-12-native-generic-gate')


def run_case(spec, paired, old, source, weight, we, native, output):
    index = spec['index']
    assert array_identity(weight) == paired['fixed_weight_identity']
    m, k, n = paired['matrix_shape']
    wc = np.ldexp(weight, -np.repeat(we, 256)[:k]).astype(np.int32)
    shifts, l1 = fixed_shifts(wc)
    assert max(l1) <= 32639  # Fixed before the current bank; two exact planes suffice.
    code, se = source_codes(source)
    q = reconstructed_source(code, se)
    assert array_identity(q) == old['native_candidate_identity']
    dcode, de, dnorms, rho_d, source_work = encode_source(source, q, se, wc, we)
    cheap = source_metadata(source, q, se, wc, we, include_residual=False)
    lower, upper = cheap['model'].norm(native['low_output'])
    np.testing.assert_array_equal(np.array([lower, upper]), native['low_norm_bounds'])
    primary = Counter(abs=source.size, max=source.size - se.size, scale=source.size, rne=source.size,
        compare=2 * se.size, exponent_select=se.size, primary_quantizer_read_bytes=source.nbytes,
        primary_quantizer_write_bytes=source.size)
    bridge_work, kernel = [], []
    for radius, work in ((cheap['kernel_radius'], cheap['model'].work), (native['kernel_radius'], old['common_work'])):
        one = ScalarModel()
        kernel.append(one.operation('add', radius, rho_d))
        bridge_work.append(dict(Counter(work) + one.work + source_work + primary))
    tables = [calibration(63, 100), calibration(63, 100 * paired['union_groups'])]
    rng = np.random.Generator(np.random.PCG64(1712000 + 100 * index))
    signs = 2 * rng.integers(0, 2, (16, 127, n), dtype=np.int8)[:, :63] - 1
    accepted = np.zeros((2, 2, 2, 4, 16), dtype=bool)
    lhs, rhs = [np.zeros(accepted.shape, dtype=np.float32) for _ in range(2)]
    runtime = np.zeros(accepted.shape, dtype=np.int64)
    observations = np.zeros((2, 16, m, 63), dtype=np.float32)
    radii = np.zeros((2, 16), dtype=np.float32)
    prep_ops = np.zeros((2, 16), dtype=np.int64)
    activity = np.zeros((2, 16), dtype=np.int64)
    banks = []
    for bank_index in range(16):
        coefficient, checked, _ = prepare(weight, we, signs[bank_index:bank_index + 1])
        np.testing.assert_array_equal(checked, wc)
        # Prespecified domain-separated diagnostic coins. This deterministic
        # recipe is not a proof of conditional iid native randomness.
        seed = [2026, 12, 12, 611, index, bank_index]
        generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
        dither = generator.integers(-128, 128, (63, k), dtype=np.int16).astype(np.int32)
        records = []
        for kind in range(2):
            bank, be, weighted, components, preparation = prepare_bank(coefficient, we, kind, shifts, dither)
            frame, observation, radius, observation_work = observe(dcode, de, bank, be, weighted, dnorms, kind)
            observations[kind, bank_index] = observation
            radii[kind, bank_index] = radius
            prep_ops[kind, bank_index] = primitive_count(preparation)
            activity[kind, bank_index] = np.count_nonzero(dcode, axis=0).astype(np.int64) @ np.count_nonzero(bank, axis=0).astype(np.int64)
            gates = []
            for bridge in range(2):
                scoped = []
                for scope in range(2):
                    by_budget = []
                    for budget, tolerance in enumerate(BUDGETS):
                        scalar = ScalarModel()
                        accepted[kind, bridge, scope, budget, bank_index], lhs[kind, bridge, scope, budget, bank_index], rhs[kind, bridge, scope, budget, bank_index] = scalar.gate(
                            observation, radius, kernel[bridge], lower, tables[scope], tolerance)
                        work = Counter(bridge_work[bridge]) + observation_work + scalar.work
                        runtime[kind, bridge, scope, budget, bank_index] = primitive_count(work)
                        by_budget.append(dict(scalar.work))
                    scoped.append(by_budget)
                gates.append(scoped)
            records.append(dict(bank_identity=array_identity(bank), frame_identity=array_identity(frame),
                bank_exponents=be.tolist(), weighted_norms=weighted.tolist(), component_norms=components.tolist(),
                preparation_work=dict(preparation), observation_work=dict(observation_work), gate_work=gates))
        banks.append(dict(dither_seed=seed, dither_identity=array_identity(dither), representations=records))
    resources = resource_prices(paired['matrix_shape'], paired['full_invocation_rows'], accepted)
    groups = (paired['full_invocation_rows'] or m) // m
    total_ops, sign_bits, dither_bytes = [], [], []
    for enabled, profile in zip(resources['enabled'], preparation_profiles(paired['matrix_shape'], paired['full_invocation_rows']), strict=True):
        multiplier = profile['preparation_passes'] * profile['packed_banks'] / profile['consumed_visits'] / groups
        total_ops.append(runtime + prep_ops[:, None, None, None, :] * multiplier if enabled else np.zeros(runtime.shape))
        sign_bits.append(np.full((2, 16), 63 * n * multiplier if enabled else 0.))
        dither_bytes.append(np.array([np.zeros(16), np.full(16, 63 * k * multiplier if enabled else 0.)]))
    total_ops = np.stack(total_ops)
    statistics = f'case{index:02d}.npz'
    np.savez_compressed(output / statistics, observations=observations, observation_radius=radii,
        accepted=accepted, served_low=accepted[None] & resources['enabled'][:, None, None, None, None, None],
        gate_lhs=lhs, gate_rhs=rhs, runtime_primitive_operations=runtime, prepared_primitive_operations=prep_ops,
        total_primitive_operations=total_ops, combined_kernel_radius=np.array(kernel), source_radius=rho_d,
        residual_block_norms=dnorms, logical_sign_bits=np.stack(sign_bits), logical_dither_bytes=np.stack(dither_bytes),
        nonzero_observer_macs=activity, **{key: value for key, value in resources.items() if isinstance(value, np.ndarray)})
    record = dict(index=index, family=spec['family'], shape=paired['matrix_shape'], full_rows=paired['full_invocation_rows'],
        union_groups=paired['union_groups'], fixed_weight_identity=paired['fixed_weight_identity'], tables=tables,
        fixed_shifts=shifts.tolist(), weight_l1_bounds=l1.tolist(), residual_code_identity=array_identity(dcode),
        bridge_work=bridge_work, source_encoding_work=dict(source_work), banks=banks,
        cheap_receiving_radius=float(cheap['kernel_radius']), old_receiving_radius=float(native['kernel_radius']),
        low_norm_bounds=[float(lower), float(upper)], baseline_issues=resources['baseline_issues'],
        baseline_rhs_program_bytes=resources['baseline_rhs_program_bytes'], baseline_result_updates=resources['baseline_issues'] * 128,
        nonzero_high_receiving_macs=int(np.count_nonzero(source, axis=0).astype(np.int64) @ np.count_nonzero(wc, axis=0).astype(np.int64)),
        nonzero_low_receiving_macs=int(np.count_nonzero(code, axis=0).astype(np.int64) @ np.count_nonzero(wc, axis=0).astype(np.int64)),
        primary_admissions=accepted[:, :, 1, 3].sum(axis=-1).tolist(), old_primary_admissions=int(native['accepted'][1, 3].sum()),
        statistics=statistics, statistics_sha256=sha256((output / statistics).read_bytes()).hexdigest())
    return record, resources, total_ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    names = (Path(__file__).name, 'observer_representations.py', 'finite_dither_native.py', 'low_precision_observer.py',
        'native_scalar_gate.py', 'native_receiving_kernels.py', 'paired_probe_native.py', 'probe_bank_preparation.py',
        'probe_native_generic_gate.py', 'probe_norm_probe_sampling.py', 'bounded_remote_parameters.py',
        'full_operator_geometry.py', 'experiment_evidence.py', 'array_evidence_audit.py', 'norm_probe_sampling.py',
        'probe_receiver_witness_headroom.py')
    provenance = source_provenance(ROOT, names)
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    inputs = parents[0][0]
    iz, pz, nz = [z for _, z in parents]
    paired, native = [json.loads(z.read('report.json')) for z in (pz, nz)]
    parameters = download_cases(inputs['weight_selection'], args.transient_cache)
    assert parameters == paired['parameters'] == native['parameters']
    report = dict(status='running', scope=__doc__, **provenance, parameters=parameters,
        parents={name: manifest['capsule_sha256'] for name, (manifest, _) in zip(PARENTS, parents, strict=True)},
        representations=list(KINDS), bridges=['primary_amax', 'full_source_norms'], cases=[],
        budgets=[str(v) for v in BUDGETS], count=63, banks=16, conditional_random_law=True,
        native_rng_network_quality_schedule_energy_or_novelty_validated=False,
        candidate_paid_first=True, extra_runtime_full_reference_gemm=False,
        unsupported_policy='Stop with partial evidence; never clip/resample/filter a realized bank',
        energy_contract='Retained baseline/policy work vectors; use nonoverlapping prices and compare p dot policy with p dot baseline, no fitted power constants',
        result_updates='Full128-output tile updates, including initial zero addition, retained for baseline and policy; unit assignment/overlap unknown',
        memory='64MiB on-chip general; shared2MiB ARG/2MiB RESULT; prepared banks require explicit lifetimes/staging, no whole-call fit claim',
        fixed_weight_metadata={},
        fixed_metadata_cost='Once per weight version, not free: retained initial work must be amortized over a declared number of invocations; not hidden in the fresh-bank ledger')
    cache, family_resources, family_work = {}, [], []
    for spec, p, old in zip(inputs['cases'], paired['cases'], native['cases'], strict=True):
        source = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False))
        wi = spec['weight_index']
        if wi not in cache:
            ws = inputs['weight_selection']['cases'][wi]
            original = cached_tensor(args.transient_cache, ws, parameters['cases'][wi], 'weight')
            cache[wi] = reconstruct_w8(original.reshape(original.shape[0], -1))
            wn, wk = cache[wi][0].shape
            report['fixed_weight_metadata'][str(wi)] = dict(shape=[wn, wk],
                code_square_operations=wn * wk, absolute_value_operations=wn * wk,
                column_l1_additions=wk * (wn - 1), code_square_reduction_additions=wn * wk - math.ceil(wk / 128),
                k128_to_k256_additions=math.ceil(wk / 128) - math.ceil(wk / 256),
                k256_norm_unsigned_accumulator_bits=(wn * 256 * 127 ** 2).bit_length(),
                static_scalar_words=wk + math.ceil(wk / 128) + math.ceil(wk / 256),
                amortization_invocations=None)
        record, resources, work = run_case(spec, p, old, source, *cache[wi], load_arrays(nz, old), args.output)
        report['cases'].append(record)
        if spec['family'] == 'sana':
            family_resources.append(resources)
            family_work.append(work / record['baseline_issues'])
        save_report(args.output / 'report.json', report)
        print(dict(index=record['index'], primary_admissions=record['primary_admissions'], old=record['old_primary_admissions']), flush=True)
    means = {key: np.stack([r[key] for r in family_resources]).mean(axis=(0, -1)).tolist()
             for key in ('issue_cost', 'high_issue_fraction', 'low_issue_fraction')}
    issue = np.array(means['issue_cost'])
    work = np.stack(family_work).mean(axis=(0, -1))
    means['serialized_128_lane_controller_only'] = (issue + work / 128).tolist()
    means['serialized_128_lane_all_result_updates'] = (issue + work / 256).tolist()
    means['primary_issue'] = issue[:, :, :, 1, 3].tolist()
    means['extra_program_bytes'] = np.stack([r['extra_program_bytes'] for r in family_resources]).mean(axis=(0, -2)).tolist()
    means['scope'] = 'Six actual16-row captures only; two result-unit scenarios, neither is measured target performance or energy'
    report.update(status='complete', sana_controls=means)
    save_report(args.output / 'report.json', report)
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
