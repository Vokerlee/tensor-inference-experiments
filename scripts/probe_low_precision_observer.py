"""One fixed eight-group opportunity test for an INT8 error observer.

No new captures, banks, receiving outputs or neural model execution. Four
bounded remote parameter intervals reconstruct the same fixed weight words.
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
from low_precision_observer import CONTROLS, OPERATIONS, observe, prepare_observer, resource_prices, source_metadata
from native_receiving_kernels import reconstructed_source, source_codes
from native_scalar_gate import ScalarModel, calibration
from paired_probe_native import prepare
from probe_bank_preparation import preparation_profiles
from probe_native_generic_gate import BUDGETS, load_arrays
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-11-paired-probe-sampling',
           '2026-12-12-native-generic-gate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    scripts = (Path(__file__).name, 'low_precision_observer.py', 'native_scalar_gate.py',
        'native_receiving_kernels.py', 'paired_probe_native.py', 'probe_bank_preparation.py',
        'probe_native_generic_gate.py', 'probe_norm_probe_sampling.py', 'bounded_remote_parameters.py',
        'full_operator_geometry.py', 'experiment_evidence.py', 'array_evidence_audit.py',
        'norm_probe_sampling.py', 'probe_receiver_witness_headroom.py')
    provenance = source_provenance(ROOT, scripts)
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    inputs = parents[0][0]
    iz, pz, nz = [z for _, z in parents]
    paired, previous = [json.loads(z.read('report.json')) for z in (pz, nz)]
    parameters = download_cases(inputs['weight_selection'], args.transient_cache)
    assert parameters == paired['parameters'] == previous['parameters']
    report = dict(status='running', scope=__doc__, **provenance, parameters=parameters,
        parents={name: manifest['capsule_sha256'] for name, (manifest, _) in zip(PARENTS, parents, strict=True)},
        controls=list(CONTROLS), primary_control='delta_gram', cases=[],
        budgets=[str(eps) for eps in BUDGETS], count=63, banks=16,
        arithmetic='Proposed signed INT8 K256 observer; exact INT32 tiles and POT conversion, ordered normal FP32 merges',
        conditional_risk='Same fixed iid Rademacher model; PCG64 diagnostic does not validate native RNG',
        spectral_control_is_unpaid_uncertified=True, candidate_paid_first=True,
        extra_runtime_full_reference_gemm=False, full_network_quality_energy_or_schedule_validated=False,
        failure_policy='Unsupported arithmetic terminates with retained partial records; never resample or filter a bank',
        memory_scope='Python arrays are reference storage. Explicit on-chip general-memory staging traffic is charged; no all-arrays-fit claim',
        hardware_scope='64MiB on-chip general; shared2MiB ARG;2MiB RESULT;256 LHS bytes and128 FP32 returns; INT8K256 proposed')
    cache, family_issue, family_program, family_runtime, family_prep = {}, [], [], [], []
    for spec, p, old in zip(inputs['cases'], paired['cases'], previous['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert p['index'] == old['index'] == index
        source = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False))
        if wi not in cache:
            ws = inputs['weight_selection']['cases'][wi]
            original = cached_tensor(args.transient_cache, ws, parameters['cases'][wi], 'weight')
            cache[wi] = reconstruct_w8(original.reshape(original.shape[0], -1))
        weight, we = cache[wi]
        assert array_identity(weight) == p['fixed_weight_identity']
        native = load_arrays(nz, old)
        high, low = native['high_output'], native['low_output']
        codes, se = source_codes(source)
        q = reconstructed_source(codes, se)
        assert array_identity(q) == old['native_candidate_identity']
        wc = np.ldexp(weight, -np.repeat(we, 256)[:weight.shape[1]]).astype(np.int32)
        metadata = source_metadata(source, q, se, wc, we)
        common = metadata['model']
        zlow, zhigh = common.norm(low)
        # Primary quantizer is paid separately from its reused maxima. These
        # are unfused primitive counts, not a measured frontend schedule.
        common.work.update(abs=source.size, max=source.size - se.size,
                           scale=source.size, rne=source.size,
                           primary_quantizer_read_bytes=source.nbytes,
                           primary_quantizer_write_bytes=source.size)
        tables = [calibration(63, 100), calibration(63, 100 * p['union_groups'])]
        rng = np.random.Generator(np.random.PCG64(1712000 + 100 * index))
        signs = 2 * rng.integers(0, 2, (16, 127, len(weight)), dtype=np.int8)[:, :63] - 1
        accepted = np.zeros((4, 2, 4, 16), dtype=bool)
        lhs, rhs = [np.zeros(accepted.shape, dtype=np.float32) for _ in range(2)]
        runtime = np.zeros(accepted.shape, dtype=np.int64)
        observations, radii, native_radii, descriptors, grams, prep_counts = [], [], [], [], [], []
        records = []
        for bank in range(16):
            coefficients, checked, _ = prepare(weight, we, signs[bank:bank + 1])
            np.testing.assert_array_equal(checked, wc)
            prepared = prepare_observer(coefficients, we)
            observation, allowances, native_allowance, observer_work, dc = observe(source, q, se, prepared, metadata)
            bank_gate_work = []
            for control in range(4):
                scoped = []
                for scope in range(2):
                    by_budget = []
                    for b, tolerance in enumerate(BUDGETS):
                        scalar = ScalarModel()
                        accepted[control, scope, b, bank], lhs[control, scope, b, bank], rhs[control, scope, b, bank] = scalar.gate(
                            observation, allowances[control], metadata['kernel_radius'], zlow, tables[scope], tolerance)
                        work = common.work + Counter(observer_work[control]) + scalar.work
                        runtime[control, scope, b, bank] = sum(work[k] for k in OPERATIONS)
                        by_budget.append(dict(scalar.work))
                    scoped.append(by_budget)
                bank_gate_work.append(scoped)
            observations.append(observation)
            radii.append(allowances)
            native_radii.append(native_allowance)
            descriptors.append(prepared['descriptors'])
            grams.append(prepared['grams'])
            prep_counts.append([sum(w.get(k, 0) for k in OPERATIONS) for w in prepared['preparation_work']])
            records.append(dict(observer_codes=array_identity(prepared['codes']),
                observer_exponents=prepared['exponents'].tolist(), residual_codes=array_identity(dc),
                block_norms=prepared['block_norms'].tolist(), remainder_bf16_exact=True,
                preparation_work=prepared['preparation_work'], observer_work=observer_work, gate_work=bank_gate_work))
        issue, program, enabled, baseline = resource_prices(p['matrix_shape'], p['full_invocation_rows'], accepted)
        # Preparation work paid over actual invocation groups, including the
        # unused bank in the one-consumed-visit pool. Runtime is not amortized.
        groups = (p['full_invocation_rows'] or len(source)) // len(source)
        prep_counts = np.array(prep_counts).T
        prep_per_group = np.stack([prep_counts * (pr['preparation_passes'] * pr['packed_banks'] /
            pr['consumed_visits']) / groups for pr in preparation_profiles(p['matrix_shape'], p['full_invocation_rows'])])
        total_work = runtime[None] + prep_per_group[:, :, None, None, :]
        total_work = np.where(enabled[:, :, None, None, None], total_work, 0.)
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, observations=np.stack(observations),
            observation_radius=np.stack(radii), native_observation_radius=np.array(native_radii),
            descriptors=np.stack(descriptors), native_grams=np.stack(grams),
            accepted=accepted, served_low=accepted[None] & enabled[:, :, None, None, None],
            gate_lhs=lhs, gate_rhs=rhs, issue_cost=issue, extra_program_bytes=program,
            enabled=enabled, runtime_primitive_operations=runtime,
            prepared_primitive_operations=prep_counts, total_primitive_operations=total_work,
            kernel_radius=metadata['kernel_radius'], low_norm_bounds=np.array([zlow, zhigh]),
            residual_block_bounds=metadata['residual_block_bounds'],
            residual_bound=metadata['residual_bound'], residual_encoding_bound=metadata['residual_encoding_bound'])
        record = dict(index=index, network=spec['family'], shape=p['matrix_shape'], full_rows=p['full_invocation_rows'],
            union_groups=p['union_groups'], fixed_weight_identity=p['fixed_weight_identity'], tables=tables,
            common_work=dict(common.work), cheap_high_radius=float(metadata['high']), cheap_low_radius=float(metadata['low']),
            source_norm_bounds=[[float(x) for x in row] for row in metadata['source_norm_bounds']],
            parent_high_output=array_identity(high), parent_low_output=array_identity(low),
            baseline_issues=baseline, banks=records, statistics=filename,
            statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest(),
            primary_admissions=accepted[:, 1, 3].sum(axis=-1).tolist(),
            primary_issue=issue[:, :, 1, 3].mean(axis=-1).tolist(),
            old_primary_admissions=int(native['accepted'][1, 3].sum()),
            static_encoding_staging_bytes_per_bank=7 * 4 * 63 * source.shape[1],
            observer_padded_rhs_bytes=2 * math.ceil(source.shape[1] / 256) * 256 * 128,
            gram_padded_rhs_bytes=2 * math.ceil(source.shape[1] / 128) * 128 * 128,
            observer_fp32_return_bytes=512 * len(source) * math.ceil(source.shape[1] / 256))
        report['cases'].append(record)
        if spec['family'] == 'sana':
            family_issue.append(issue)
            family_program.append(program)
            family_runtime.append(total_work / baseline)
        save_report(args.output / 'report.json', report)
        print(json.dumps({key: record[key] for key in ('index', 'primary_admissions', 'old_primary_admissions', 'primary_issue')}), flush=True)
    issues = np.stack(family_issue).mean(axis=(0, -1))
    programs = np.stack(family_program).mean(axis=(0, -2))
    work = np.stack(family_runtime).mean(axis=(0, -1))
    report['sana_controls'] = dict(issue=issues.tolist(), primary_issue=issues[:, :, 1, 3].tolist(),
        primitive_operations_per_high_issue=work.tolist(),
        programming=[dict(price=w, prices=(issues[..., None] +
            w * programs / (16 * 23 * 9 * 256)).tolist()) for w in (0., .1, 1.)],
        serialized_uniform_128_lane_cost=(issues + work / 128).tolist(),
        scope='Six saved16-row groups only; preparation amortized over actual1024-row calls, not replicated outputs',
        additional_unpriced='RNG, bank lifetime/control, exact encoding ports, latency, tile scheduling and physical energy')
    report['status'] = 'complete'
    save_report(args.output / 'report.json', report)
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
