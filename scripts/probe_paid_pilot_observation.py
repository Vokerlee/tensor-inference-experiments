"""Saved-data paid acquisition: all eight old cohorts, no weights or inference.

Fixed 63 directions; primary first-row pilot and multiplier1. Sensitivities
are prespecified controls, not a per-case fitted controller. Old16 banks only
check arithmetic/decisions, not rare-risk rates or an input population.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from experiment_evidence import source_provenance, save_report
from paid_pilot_observation import AGGRESSIVENESS, BUDGETS, PILOT_ROWS, PROBES, costs, decisions, layout
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-exact-residual-observation', '2026-12-11-paired-probe-native',
           '2026-12-11-paired-probe-sampling')
METRICS = ('issue_cost', 'observer_lhs_bytes', 'observer_rows', 'fp32_return_bytes',
           'quantization_elements', 'extra_pe_program_bytes', 'extra_tile_setups',
           'general_to_argument_source_bytes', 'general_candidate_write_bytes',
           'source_statistic_groups', 'norm_square_elements')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, 'paid_pilot_observation.py',
        'probe_norm_probe_sampling.py', 'experiment_evidence.py', 'array_evidence_audit.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    archives = [z for _, z in parents]
    direct, native, paired = [json.loads(z.read('report.json')) for z in archives]
    assert all(json.loads(z.read('audit.json'))['status'] == 'passed' for z in archives)
    report = dict(status='running', scope=__doc__, **provenance, cases=[],
        parent_capsules={n: m['capsule_sha256'] for n, (m, _) in zip(PARENTS, parents, strict=True)},
        fixed_count=PROBES, banks=16, pilot_rows=PILOT_ROWS, aggressiveness=AGGRESSIVENESS,
        budgets=BUDGETS, gate_risk=.002, gate_split=.5, schedules=['cohort_local', 'invocation_batched'],
        dimensions=['candidate', 'scope', 'budget', 'pilot_rows', 'aggressiveness', 'bank'],
        primary=dict(candidate=0, scope=1, budget=3, pilot_rows=0, aggressiveness=2),
        no_new_weights_or_models_or_inference=True, full_preparation_paid_even_after_abort=True,
        pilot_work_reused=True, acquisition_is_not_accuracy_certificate=True,
        marginal_risk_argument='served-low A AND B is a subset of fixed full-gate A; no conditional-risk claim',
        other_groups_replicated=False, input_population_or_empirical_risk_validated=False,
        actual_device_or_final_task_or_energy_validated=False,
        programming_price_unit='PE-program byte cost / 256-byte-LHS issue byte cost; unspecified RHS rate',
        sensitivity_programming_prices=[0., .01, .1, 1.], sensitivity_setup_cycles=[0., 128., 1024.])
    total_events = total_gate = 0
    sana_costs = []
    sana_programs = []
    sana_setups = []
    for dr, nr, pr in zip(direct['cases'], native['cases'], paired['cases'], strict=True):
        index = dr['index']; assert nr['index'] == pr['index'] == index
        plan = layout(dr['matrix_shape'], dr['full_invocation_rows'], dr['planes'])
        with np.load(io.BytesIO(archives[1].read(nr['statistics'])), allow_pickle=False) as a:
            errors = a['native_error_observations'].copy()
            reference = a['native_reference_observations'].copy()
            ry = a['reference_radii'][:, -1].copy()
        with np.load(io.BytesIO(archives[0].read(dr['statistics'])), allow_pickle=False) as a:
            for j, mode in enumerate(a['direct_modes']):
                errors[int(mode)] = a['direct_error_observations'][j]
            re = a['routed_error_radii'][:, 1, :, -1].copy()
            prior_counts = a['routed_admissions'][:, 2, :, 0, 2, :, -1].copy()
        table = np.asarray(paired['calibration_tables'][str(pr['union_groups'])])[:, 0, 2, 62]
        shape = (4, 2, 4, 4, 5, 16)
        data = {n: np.empty(shape, dtype=bool) for n in ('full_gate', 'acquire', 'served_low')}
        for name in METRICS:
            tail = (2, 2) if name in ('extra_pe_program_bytes', 'extra_tile_setups') else ()
            data[name] = np.empty(shape + tail)
        primary = []
        for mode in range(4):
            for scope in range(2):
                ell, upper = table[scope]
                for budget, tolerance in enumerate(BUDGETS):
                    for pi, rows in enumerate(PILOT_ROWS):
                        for ai, aggressiveness in enumerate(AGGRESSIVENESS):
                            a, b, low = decisions(errors[mode], reference, re[mode], ry,
                                ell, upper, tolerance, rows, aggressiveness)
                            c = costs(plan, b, low, rows)
                            key = (mode, scope, budget, pi, ai)
                            data['full_gate'][key], data['acquire'][key], data['served_low'][key] = a, c['acquire'], c['served_low']
                            for name in METRICS:
                                data[name][key] = c[name]
                            assert int(a.sum()) == prior_counts[mode, scope, budget]
                            total_events += len(a); total_gate += len(a)
        for mode in range(4):
            key = (mode, 1, 3, 0, 2)
            a = data['full_gate'][key]; b = data['acquire'][key]; low = data['served_low'][key]
            geometry_only = costs(plan, np.ones(16, dtype=bool), a, 16)
            always = PROBES / plan['scope_rows'] + 2 / plan['n_panels'] + np.where(a, plan['k_low'] / plan['k_high'], 1.)
            price = data['issue_cost'][key]
            prog = data['extra_pe_program_bytes'][key]
            setups = data['extra_tile_setups'][key]
            grid = []
            for wp in report['sensitivity_programming_prices']:
                for setup in report['sensitivity_setup_cycles']:
                    paid = price[:, None, None] + wp * prog / (plan['baseline_issues'] * 256) + setup * setups / plan['baseline_issues']
                    grid.append(dict(programming_price=wp, setup_cycles=setup,
                                     mean_cost_by_schedule_bound=paid.mean(axis=0).tolist()))
            primary.append(dict(label=native['candidate_labels'][mode], full_admitted=int(a.sum()),
                acquired=int(b.sum()), served_low=int(low.sum()), admissions_lost_to_acquisition_or_geometry=int((a & ~b).sum()),
                mean_issue_cost=float(price.mean()), mean_always_observe_cost=float(always.mean()),
                mean_geometry_only_cost=float(geometry_only['issue_cost'].mean()),
                mean_reference_cost=1., offline_acquisition_oracle_cost=float(np.minimum(1., always).mean()),
                mean_extra_pe_program_bytes=prog.mean(axis=0).tolist(),
                paid_price_sensitivity=grid))
        summary = {name: data[name].mean(axis=5).tolist() for name in
            ('issue_cost', 'extra_pe_program_bytes', 'extra_tile_setups')}
        summary.update(acquisition_counts=data['acquire'].sum(axis=5).tolist(),
                       served_low_counts=data['served_low'].sum(axis=5).tolist())
        if dr['network'] == 'sana':
            sana_costs.append(data['issue_cost'][0, 1, 3].mean(axis=-1))
            sana_programs.append(data['extra_pe_program_bytes'][0, 1, 3].mean(axis=2))
            sana_setups.append(data['extra_tile_setups'][0, 1, 3].mean(axis=2))
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, **data)
        report['cases'].append(dict(index=index, network=dr['network'], layout=plan,
            full_gate_admissions=prior_counts.tolist(), primary=primary, sensitivity_summary=summary,
            fixed_counters={name: np.asarray(costs(plan, np.ones(16, dtype=bool), np.ones(16, dtype=bool), 1)[name]).tolist()
                for name in ('general_to_argument_bank_bytes', 'general_to_argument_extra_weight_bytes', 'coefficient_metadata_elements')},
            source_staging_schedule='quantizer reads X; materializes D/Q in general memory; separate X/D or X/Q observer reads; main reads retained X or Q',
            residual_formation_elements='equal quantization_elements for exact-D modes; zero extra residual formation for legacy Q/X modes',
            full_gate_admissions_are_arithmetic_controls=True,
            statistics=filename,
            statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
        print(json.dumps(dict(case=index, primary=primary[0]['mean_issue_cost'],
                              acquired=primary[0]['acquired'], admitted=primary[0]['served_low'])), flush=True)
    mean_cost = np.stack(sana_costs).mean(axis=0)
    mean_program = np.stack(sana_programs).mean(axis=0)
    mean_setups = np.stack(sana_setups).mean(axis=0)
    best = np.unravel_index(mean_cost.argmin(), mean_cost.shape)
    baseline_issues = report['cases'][2]['layout']['baseline_issues']
    report['sana_unweighted_saved_groups'] = dict(
        scope='six saved groups and sixteen old banks; not a full invocation or model workload law',
        mean_issue_cost_by_pilot_multiplier=mean_cost.tolist(), primary_cost=float(mean_cost[0, 2]),
        posthoc_best_sensitivity=dict(pilot_rows=PILOT_ROWS[best[0]], aggressiveness=AGGRESSIVENESS[best[1]],
                                     issue_cost=float(mean_cost[best])),
        mean_extra_program_bytes_by_pilot_multiplier=mean_program.tolist(),
        mean_extra_setups_by_pilot_multiplier=mean_setups.tolist(),
        paid_sensitivity=[dict(programming_price=w, setup_cycles=s,
            costs_by_pilot_multiplier_schedule_bound=(mean_cost[..., None, None] +
                w * mean_program / (baseline_issues * 256) + s * mean_setups / baseline_issues).tolist())
            for w in report['sensitivity_programming_prices'] for s in report['sensitivity_setup_cycles']])
    for z in archives:
        z.close()
    report.update(status='complete', acquisition_events=total_events, full_gate_events=total_gate,
                  new_random_banks=0, downloaded_parameter_bytes=0)
    save_report(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
