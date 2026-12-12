"""Finite feedback premises and matched-risk saved-group eligibility.

Conditional array-work scenarios are not temporal traces or total policy costs.
No new weights, sources, random banks or receiving GEMMs are needed.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from experiment_evidence import save_report, source_provenance
from feedback_bank_lifetime import explicit_targets, finite_traces, from_norm, query_vertices
from native_scalar_gate import ScalarModel, calibration
from probe_native_generic_gate import load_arrays
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-exact-residual-observation', '2026-12-12-native-generic-gate',
           '2026-12-12-observer-representations', '2026-12-12-observer-source-exactness')
CONFIGS = [(lifetime, budget) for lifetime in (1, 2, 4, 8, 20) for budget in (1, 2, 4)]
FORMS = ('bf16_full_norm', 'exact_int8_cheap', 'exact_int8_full_norm')


def finite_checks():
    tree = []
    for lifetime in range(1, 5):
        for groups in range(1, 4):
            for budget in range(lifetime * groups + 1):
                count = query_vertices(lifetime, groups, budget)
                assert count == len(explicit_targets(lifetime, groups, budget))
                tree.append(dict(lifetime=lifetime, groups=groups, budget=budget, vertices=count))
    traces = {str(b): finite_traces(b) for b in range(5)}
    return dict(tree=tree, traces=traces, hidden_seed_mutation=finite_traces(1, hidden_seed=True),
        fixed_state_failure_numerator={'root': 0, 'informative_depth1': 0, 'informative_depth2': 0,
                                       'each_of_eight_final_targets': 1}, denominator=8,
        scope='Abstract exact uniform eight-seed law; not a native random-sign or neural benchmark')


def conditional_work(shape, full_rows, accepted, tables):
    m, k, n = shape
    g = (full_rows or m) // m
    h, j, p = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
    baseline = m * h * p
    bh, bl = 2 * h * 128 * p * 128, 2 * j * 256 * p * 128
    issue = np.zeros((2,) + accepted.shape)
    program = np.zeros(issue.shape + (2,))
    configured = np.zeros(issue.shape[:-2], dtype=bool)
    for orientation in range(2):
        setup = (63 * p * h if orientation == 0 else k * p) / (g * baseline)
        setup_program = (bh if orientation == 0 else 2 * p * 128 * 128) / g
        for form in range(3):
            low = j / h + (1 / p if form == 0 else j / (h * p))
            bank = 2 * h * 128 * 128 if form == 0 else 2 * j * 256 * 128
            for config, (lifetime, _) in enumerate(CONFIGS):
                for policy in range(2):
                    pos = orientation, form, config, policy
                    amortization = lifetime if policy else 1
                    prep = setup / amortization
                    on = tables[config]['valid'] and tables[config]['tables'][policy]['enabled'] and low + prep < 1
                    configured[pos] = on
                    chosen = accepted[form, config, policy]
                    issue[pos] = low + prep + ~chosen if on else np.ones(chosen.shape)
                    lower = (np.where(chosen, bl - bh, bl) + bank) / g
                    upper = np.full(chosen.shape, (bl + bank) / g) if g > 1 else lower
                    if on:
                        program[pos] = np.stack((lower, upper), axis=-1) + setup_program / amortization
    return dict(conditional_issue=issue, conditional_lhs_bytes=issue * baseline * 256,
                conditional_fp32_return_bytes=issue * baseline * 512,
                conditional_rhs_program_extra=program, configured=configured)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    provenance = source_provenance(ROOT, (Path(__file__).name, 'feedback_bank_lifetime.py', 'native_scalar_gate.py',
        'probe_native_generic_gate.py', 'probe_norm_probe_sampling.py', 'experiment_evidence.py'))
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    direct, native, representation, counted = [json.loads(z.read('report.json')) for _, z in parents]
    report = dict(status='running', scope=__doc__, **provenance,
        parents={name: m['capsule_sha256'] for name, (m, _) in zip(PARENTS, parents, strict=True)},
        finite=finite_checks(), configurations=CONFIGS, forms=FORMS, policies=['fresh', 'reused'],
        orientations=['row', 'column'], budgets=native['budgets'], cases=[],
        risk='Same full-lifetime alpha1/100: fresh per-group1/(100*G*L), reused1/(100*V(L,G,B))',
        contract='Fixed cohort inputs; only binary modes affect future semantic state; forced HIGH tail after B rejections; no claim of conditional iid after reuse',
        resource_scope='Counterfactual cost of querying each saved group with declared setup amortization. NOT a trace, mean over actual invocations, lower bound on full policy cost or energy. A forced tail can avoid candidate/query work.',
        missing_costs='Inherited scalar/source/prepared-encoding work, lifetime staging/ports, forced tail frequency and native prices require separate full policy accounting; they are not credited as free.',
        native_rng_network_energy_schedule_or_novelty_validated=False)
    family = []
    for d, n, r, c in zip(direct['cases'], native['cases'], representation['cases'], counted['cases'], strict=True):
        assert d['index'] == n['index'] == r['index'] == c['index']
        da, na, ra, ca = [load_arrays(parent[1], record) for parent, record in zip(parents, (d, n, r, c), strict=True)]
        groups = (n['full_rows'] or n['shape'][0]) // n['shape'][0]
        descriptors = []
        for lifetime, budget in CONFIGS:
            valid = budget <= lifetime * groups
            vertices = query_vertices(lifetime, groups, budget) if valid else 0
            descriptors.append(dict(valid=valid, vertices=vertices,
                binary_vertices=sum(math.comb(lifetime * groups, j) for j in range(1, budget + 1)) if valid else 0,
                tables=[calibration(63, 100 * lifetime * groups), calibration(63, 100 * vertices)] if valid else []))
        observations = [da['direct_error_observations'][0], ra['observations'][0], ra['observations'][0]]
        radii = [na['observation_radius'], ra['observation_radius'][0], ra['observation_radius'][0]]
        kernels = [na['kernel_radius'], ca['combined_kernel_radius'][0], ca['combined_kernel_radius'][1]]
        accepted = np.zeros((3, len(CONFIGS), 2, 4, 16), dtype=bool)
        lhs = np.full(accepted.shape, np.inf, dtype=np.float32)
        rhs = np.zeros(accepted.shape, dtype=np.float32)
        for form in range(3):
            for bank in range(16):
                upper = ScalarModel().norm(observations[form][bank])[1]
                for config, descriptor in enumerate(descriptors):
                    if not descriptor['valid']:
                        continue
                    for policy, table in enumerate(descriptor['tables']):
                        for b, tolerance in enumerate(native['budgets']):
                            pos = form, config, policy, b, bank
                            accepted[pos], lhs[pos], rhs[pos] = from_norm(upper, radii[form][bank], kernels[form],
                                na['low_norm_bounds'][0], table, tolerance)
        assert np.all(~accepted[:, :, 1] | accepted[:, :, 0])
        resources = conditional_work(n['shape'], n['full_rows'], accepted, descriptors)
        name = f"case{n['index']:02d}.npz"
        np.savez_compressed(args.output / name, accepted=accepted, gate_lhs=lhs, gate_rhs=rhs, **resources)
        record = dict(index=n['index'], family=n['network'], shape=n['shape'], full_rows=n['full_rows'], groups=groups,
            descriptors=descriptors, primary_admissions=accepted[:, :, :, 3].sum(axis=-1).tolist(),
            statistics=name, statistics_sha256=sha256((args.output / name).read_bytes()).hexdigest())
        report['cases'].append(record)
        if n['network'] == 'sana':
            family.append(resources)
        save_report(args.output / 'report.json', report)
        print(dict(index=n['index'], primary_admissions=record['primary_admissions']), flush=True)
    report['conditional_saved_sana_means'] = {
        key: np.stack([r[key] for r in family]).mean(axis=(0, -2 if key.endswith('extra') else -1)).tolist()
        for key in ('conditional_issue', 'conditional_lhs_bytes', 'conditional_fp32_return_bytes', 'conditional_rhs_program_extra')}
    report['status'] = 'complete'
    save_report(args.output / 'report.json', report)
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
