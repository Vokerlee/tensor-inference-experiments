"""Saved-data common output-panel query screen, without weights or inference.

The fixed first-panel rule and unpaid oracle orders use one common panel set
per invocation in the programming scenario. One saved group never becomes a
measured whole-call distribution. All norm gates remain FP64 diagnostics.
"""

import argparse
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from column_query_screen import BUDGETS, CAPS, ORDERS, TOTAL_CAP, cap_values, certificates, energies, paid_costs, resource_plan
from experiment_evidence import source_provenance, save_report
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-useful-row-queries', '2026-12-11-paired-probe-sampling', '2026-12-11-norm-probe-sampling')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, 'column_query_screen.py',
        'probe_norm_probe_sampling.py', 'experiment_evidence.py', 'array_evidence_audit.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    rz, pz, cz = [z for _, z in parents]
    rr, pr, cr = [json.loads(z.read('report.json')) for z in (rz, pz, cz)]
    assert all(json.loads(z.read('audit.json'))['status'] == 'passed' for z in (rz, pz, cz))
    report = dict(status='running', scope=__doc__, **provenance, cases=[], caps=CAPS, total_caps=TOTAL_CAP,
        orders=ORDERS, budgets=BUDGETS, denominators=['queried_panels_only', 'full_reference_oracle'],
        parent_capsules={n: m['capsule_sha256'] for n, (m, _) in zip(PARENTS, parents, strict=True)},
        primary=dict(mode=0, cap=0, order=0, budget=3, denominator=0, queried_panels=1),
        oracle_caps=[2, 5, 6], oracle_order=1, oracle_denominator=1,
        oracle_order_cost_condition='the saved-group oracle set is hypothetically shared by the invocation; not independently chosen by unknown groups',
        programming_prices=[0., .01, .1, 1.], setup_prices=[0., 128., 1024.],
        no_new_weights_models_inference=True, full_invocation_population_observed=False,
        native_gate_or_served_kernels_or_task_or_energy_validated=False,
        no_division_of_global_caps_among_panels=True, same_fixed_weight_quantization=True)
    sana_costs = []; sana_program = []; sana_setups = []
    panel_values = prefix_values = 0
    for row, pair, candidate in zip(rr['cases'], pr['cases'], cr['cases'], strict=True):
        index = row['index']; assert pair['index'] == candidate['index'] == index
        assert row['fixed_weight_identity'] == pair['fixed_weight_identity'] == candidate['fixed_weight_identity']
        with np.load(io.BytesIO(pz.read(pair['statistics'])), allow_pickle=False) as a:
            y = a['reference_output'].copy()
        with np.load(io.BytesIO(cz.read(candidate['statistics'])), allow_pickle=False) as a:
            z = a['candidate_outputs'].copy()
        with np.load(io.BytesIO(rz.read(row['statistics'])), allow_pickle=False) as a:
            d2 = a['residual_norm_squared'].copy()
            row_error = a['error_squared'].copy()
            row_reference = a['reference_squared'].copy()
        e, r = energies(y, z)
        np.testing.assert_allclose(e.sum(axis=-1), row_error.sum(axis=-1), rtol=1e-14)
        np.testing.assert_allclose(r.sum(), row_reference.sum(), rtol=1e-14)
        gamma = Fraction(*map(int, row['gamma_integer_l1']))
        upper = cap_values(e, d2, gamma, row['gamma_gershgorin'], row['gamma_spectral_numerical'])
        out = certificates(e, r, upper)
        selected = out['accepted_by_prefix'][..., 1:]
        plan = resource_plan(pair['matrix_shape'], pair['full_invocation_rows'])
        price = paid_costs(plan, selected)
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, panel_error_squared=e, panel_reference_squared=r,
            cap_values=upper, **out, selected_decisions=selected,
            **{name: value for name, value in price.items() if isinstance(value, np.ndarray)})
        examples = []
        for cap, name in enumerate(CAPS):
            first = []
            for order in range(2):
                allowed = np.flatnonzero(out['accepted_by_prefix'][0, cap, order, 3, 0])
                first.append(None if not len(allowed) else int(allowed[0]))
            examples.append(dict(cap=name, minimum_queries_by_order=first,
                full_gate_decisions=selected[0, cap, :, 3, 0].tolist(),
                served_low=price['served_low'][0, cap, :, 3, 0].tolist(),
                issue_prices=price['issue_cost'][0, cap, :, 3, 0].tolist(),
                full_reference_oracle_decisions=selected[0, cap, :, 3, 1].tolist()))
        report['cases'].append(dict(index=index, network=pair['network'], layer=pair['layer'], layout=plan,
            gamma_integer_l1=row['gamma_integer_l1'], gamma_gershgorin=row['gamma_gershgorin'],
            gamma_spectral_numerical=row['gamma_spectral_numerical'],
            fixed_weight_identity=row['fixed_weight_identity'], profitable_panel_counts=(np.flatnonzero(price['enabled']) + 1).tolist(),
            primary_by_cap=examples, general_reservation_bytes=price['general_reservation_bytes'].tolist(),
            argument_reservation_bytes=price['argument_reservation_bytes'], result_reservation_bytes=price['result_reservation_bytes'],
            capacity_legal=price['capacity_legal'].tolist(), statistics=filename,
            statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
        if pair['network'] == 'sana':
            sana_costs.append(price['issue_cost'][0, :, :, 3, 0])
            sana_program.append(price['extra_pe_program_bytes'][0, :, :, 3, 0])
            sana_setups.append(price['extra_tile_setups'][0, :, :, 3, 0])
        panel_values += e.size; prefix_values += out['accepted_by_prefix'].size
        print(json.dumps(dict(case=index, panels=plan['panels'], primary_low=bool(price['served_low'][0, 0, 0, 3, 0, 0]),
                              primary_issue=float(price['issue_cost'][0, 0, 0, 3, 0, 0]))), flush=True)
    mean_cost = np.stack(sana_costs).mean(axis=0)
    mean_program = np.stack(sana_program).mean(axis=0)
    mean_setups = np.stack(sana_setups).mean(axis=0)
    baseline = report['cases'][2]['layout']['baseline_issues']
    report['sana_unweighted_controls'] = dict(scope='six saved groups; hypothetical common queried set; no unknown-group replication',
        primary_cost=float(mean_cost[0, 0, 0]), mean_issue_prices=mean_cost.tolist(),
        mean_extra_program_bytes=mean_program.tolist(), mean_extra_setups=mean_setups.tolist(),
        paid_sensitivity=[dict(programming_price=w, setup_price=s,
            mean_prices=(mean_cost[..., None] + w * mean_program / (baseline * 256) + s * mean_setups / baseline).tolist())
            for w in report['programming_prices'] for s in report['setup_prices']])
    for z in (rz, pz, cz):
        z.close()
    report.update(status='complete', panel_candidate_values=panel_values, prefix_decisions=prefix_values, downloaded_parameter_bytes=0)
    save_report(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
