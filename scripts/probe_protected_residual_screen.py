"""Restore the strong generic baseline before buying protected error queries.

No new weights/models/captures/probes. Protected energies use complete saved E
as ideal paid adjoint answers; their native implementation is not established.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from experiment_evidence import source_provenance, save_report
from probe_norm_probe_sampling import capsule
from probe_bank_preparation import preparation_profiles
from protected_residual_screen import BUDGETS, POLICIES, PROJECTIONS, controls, costs, decisions


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-norm-probe-sampling', '2026-12-11-paired-probe-sampling',
           '2026-12-11-exact-residual-observation', '2026-12-11-geometry-priced-admission')


def arrays(archive, record):
    raw = archive.read(record['statistics'])
    if sha256(raw).hexdigest() != record['statistics_sha256']:
        raise ValueError('Parent array identity changed')
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, 'protected_residual_screen.py',
        'paired_probe_payback.py', 'norm_probe_ceiling.py', 'probe_norm_probe_sampling.py',
        'experiment_evidence.py', 'probe_bank_preparation.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    cz, pz, dz, gz = [archive for _, archive in parents]
    cr, pr, dr, gr = [json.loads(z.read('report.json')) for z in (cz, pz, dz, gz)]
    report = dict(status='running', scope=__doc__, **provenance, cases=[],
        parent_capsules={n: m['capsule_sha256'] for n, (m, _) in zip(PARENTS, parents, strict=True)},
        policies=[asdict(p) for p in POLICIES], projections=PROJECTIONS, budgets=BUDGETS,
        primary_baseline='unprotected63', primary_protected='pilot_basis_r2', primary_projection='array_projection',
        fixed_prepared_count=63, pilot_count=8, protected_validation_count=55,
        protected_energy_is_ideal_paid_query=True, protected_native_adjoint_implemented=False,
        native_norm_gate_served_kernels_task_or_energy_validated=False,
        full_call_population_replicated=False, no_new_weights_models_captures_or_banks=True,
        pricing_scope='Issue/program opportunity only; vector/basis work, ports and native query casting remain unvalidated')
    sana_issues, sana_programs = [], []
    sana_prepared_issues, sana_prepared_programs = [], []
    decision_values = 0
    for c, p, d, previous in zip(cr['cases'], pr['cases'], dr['cases'], gr['cases'], strict=True):
        index = c['index']
        assert p['index'] == d['index'] == previous['index'] == index
        candidate = arrays(cz, c)['candidate_outputs'][0]
        reference = arrays(pz, p)['reference_output']
        direct = arrays(dz, d)
        assert direct['direct_modes'][0] == 0
        observation = direct['direct_error_observations'][0].astype(float)
        radius = direct['routed_error_radii'][0, 1, :, -1].copy()
        error = candidate - reference
        result = controls(error, observation, radius)
        z2 = float(np.square(candidate).sum())
        accepted, calibration = decisions(result['protected_energy'], result['residual_observation_upper'], z2, p['union_groups'])
        issue, program, plans = costs(p['matrix_shape'], p['full_invocation_rows'], accepted)
        enabled = np.array([plan['enabled'] for plan in plans]).reshape(len(POLICIES), 2)
        preparation = preparation_profiles(p['matrix_shape'], p['full_invocation_rows'])
        prepared_issues, prepared_programs, prepared_enabled = [], [], []
        for variant in preparation:
            pi, pp, prep_plans = costs(p['matrix_shape'], p['full_invocation_rows'], accepted,
                preparation_fraction=variant['preparation_fraction'],
                additional_program_bytes=variant['additional_program_bytes_per_group'])
            prepared_issues.append(pi)
            prepared_programs.append(pp)
            prepared_enabled.append(np.array([plan['enabled'] for plan in prep_plans]).reshape(len(POLICIES), 2))
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, **result, accepted=accepted,
            calibration=calibration, issue_cost=issue, extra_program_bytes=program,
            enabled=enabled, served_low=accepted[:, None] & enabled[:, :, None, None, None],
            prepared_issue_cost=np.stack(prepared_issues),
            prepared_extra_program_bytes=np.stack(prepared_programs),
            prepared_enabled=np.stack(prepared_enabled),
            prepared_served_low=accepted[None, :, None] & np.stack(prepared_enabled)[:, :, :, None, None, None],
            candidate_norm_squared=z2, measured_error_squared=float(np.square(error).sum()))
        report['cases'].append(dict(index=index, network=c['network'], shape=p['matrix_shape'],
            full_rows=p['full_invocation_rows'], union_groups=p['union_groups'], plans=plans,
            preparation_profiles=preparation,
            primary_admissions=accepted[:, 1, 3].sum(axis=-1).tolist(),
            primary_issue=issue[:, 1, 1, 3].mean(axis=-1).tolist(),
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
        if c['network'] == 'sana':
            sana_issues.append(issue)
            sana_programs.append(program)
            sana_prepared_issues.append(np.stack(prepared_issues))
            sana_prepared_programs.append(np.stack(prepared_programs))
        decision_values += accepted.size
        print(json.dumps({k: report['cases'][-1][k] for k in ('index', 'primary_admissions', 'primary_issue')}), flush=True)
    mean = np.stack(sana_issues).mean(axis=(0, -1))
    program = np.stack(sana_programs).mean(axis=(0, -2))
    report['sana_unweighted_controls'] = dict(
        scope='six saved groups; no population frequency or complete-call decision law',
        issue_prices=mean.tolist(), primary_issue=mean[:, 1, 1, 3].tolist(),
        programming_sensitivity=[dict(price=w, mean_prices=(mean[..., None] +
            w * program / (16 * 23 * 9 * 256)).tolist()) for w in (0., .1, 1.)])
    prepared_mean = np.stack(sana_prepared_issues).mean(axis=(0, -1))
    prepared_program = np.stack(sana_prepared_programs).mean(axis=(0, -2))
    report['sana_preparation_controls'] = dict(
        variants=[v['name'] for v in report['cases'][2]['preparation_profiles']],
        issue_prices=prepared_mean.tolist(), primary_issue=prepared_mean[:, :, 1, 1, 3].tolist(),
        programming_sensitivity=[dict(price=w, mean_prices=(prepared_mean[..., None] +
            w * prepared_program / (16 * 23 * 9 * 256)).tolist()) for w in (0., .1, 1.)],
        pending_bank_scope='Per weight identity; general-memory retention and causal isolation are required, not established')
    for _, archive in parents:
        archive.close()
    report.update(status='complete', decision_values=decision_values)
    save_report(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
