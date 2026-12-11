"""Saved-data opportunity screen for cached paired row queries.

Eight existing groups and32 fixed candidates; no parameter downloads or new
inference. High/low outputs are prior FP64 research products, not actual served
kernels. Available metadata bounds and unpaid output/spectral oracles remain
separate. Finite gate arithmetic is not outward-certified.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from experiment_evidence import source_provenance, save_report
from norm_probe_sampling import candidate
from probe_norm_probe_sampling import capsule
from useful_row_queries import BUDGETS, CAPS, ORDERS, caps, operator_bound, paid_costs, prefixes, resource_plan


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-11-norm-probe-sampling',
           '2026-12-11-paired-probe-sampling', '2026-12-11-full-output-opportunity',
           '2026-12-11-paired-probe-native')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, 'useful_row_queries.py',
        'norm_probe_sampling.py', 'bf16_probability_counts.py', 'probe_receiver_witness_headroom.py',
        'probe_norm_probe_sampling.py', 'experiment_evidence.py', 'array_evidence_audit.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    iz, cz, pz, gz, nz = [z for _, z in parents]
    inputs = parents[0][0]
    cr, pr, gr, nr = [json.loads(z.read('report.json')) for z in (cz, pz, gz, nz)]
    assert all(json.loads(z.read('audit.json'))['status'] == 'passed' for z in (cz, pz, gz, nz))
    report = dict(status='running', scope=__doc__, **provenance, cases=[], caps=CAPS, orders=ORDERS,
        budgets=BUDGETS, denominators=['queried_rows_only', 'full_reference_oracle'],
        parent_capsules={n: m['capsule_sha256'] for n, (m, _) in zip(PARENTS, parents, strict=True)},
        primary=dict(mode=0, cap=1, order=1, budget=3, denominator=0, query_batch=1),
        programming_prices=[0., .01, .1, 1.], setup_prices=[0., 128., 1024.],
        no_new_weights_models_inference=True, native_gate_or_served_kernels_validated=False,
        cap_scope='integer metadata bound is algebraic; source norms/gates and legacy Gersh metadata FP64 diagnostics',
        oracle_caps=[3, 4, 5], oracle_order=2, oracle_denominator=1,
        full_call_population_replicated=False, old_i011_equivalence_claimed=False)
    sana_costs = []; sana_program = []; sana_setups = []
    rows_checked = prefixes_checked = 0
    for spec, c, p, g, n in zip(inputs['cases'], cr['cases'], pr['cases'], gr['cases'], nr['cases'], strict=True):
        index = spec['index']; assert all(v['index'] == index for v in (c, p, g, n))
        assert c['fixed_weight_identity'] == p['fixed_weight_identity'] == g['fixed_weight_identity'] == n['fixed_weight_identity']
        assert g['weight_pot_exponents'] == n['weight_exponents']
        x = round_bf16(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False)).astype(float)
        with np.load(io.BytesIO(cz.read(c['statistics'])), allow_pickle=False) as a:
            z = a['candidate_outputs'].copy()
        with np.load(io.BytesIO(pz.read(p['statistics'])), allow_pickle=False) as a:
            y = a['reference_output'].copy()
        error = np.square(z - y).sum(axis=-1); reference = np.square(y).sum(axis=-1)
        source_norm = np.square(x).sum(axis=-1)
        d2, range2 = [], []
        for mode in range(4):
            q = candidate(x, None if mode == 0 else 112000 + 100 * index + mode)
            d2.append(np.square(q - x).sum(axis=-1))
            bound = np.zeros(len(x))
            for first in range(0, x.shape[1], 256):
                block = x[:, first:first + 256]
                maximum = np.abs(block).max(axis=-1)
                exponent = np.array([int(np.ceil(np.log2(v / 127))) if v else 0 for v in maximum])
                bound += block.shape[1] * np.exp2(2 * exponent) * (.25 if mode == 0 else 1.)
            range2.append(bound)
        d2, range2 = np.stack(d2), np.stack(range2)
        gamma = operator_bound(x.shape[1], n['weight_exponents'], n['integer_l1_maximum'])
        upper = caps(error, d2, range2, gamma, g['gamma_gershgorin'], g['gamma_spectral_numerical'])
        out = prefixes(error, reference, upper, source_norm)
        plan = resource_plan(p['matrix_shape'], p['full_invocation_rows'])
        selected = np.take(out['accepted_by_prefix'], plan['queries'], axis=-1)
        price = paid_costs(plan, selected)
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, error_squared=error, reference_squared=reference,
            source_norm_squared=source_norm, residual_norm_squared=d2, grid_range_squared=range2,
            cap_squared=upper, **out, selected_decisions=selected,
            **{key: value for key, value in price.items() if isinstance(value, np.ndarray)})
        examples = []
        for cap, name in enumerate(CAPS):
            indices = np.flatnonzero(out['accepted_by_prefix'][0, cap, 1, 3, 0])
            examples.append(dict(cap=name, minimum_source_order_queries=None if not len(indices) else int(indices[0]),
                queried_reference_decisions=selected[0, cap, :, 3, 0].tolist(),
                queried_reference_issue_prices=price['issue_cost'][0, cap, :, 3, 0].tolist(),
                full_reference_oracle_decisions=selected[0, cap, :, 3, 1].tolist()))
        record = dict(index=index, network=p['network'], layer=p['layer'], layout=plan,
            gamma_integer_l1=[str(gamma.numerator), str(gamma.denominator)],
            gamma_gershgorin=g['gamma_gershgorin'], gamma_spectral_numerical=g['gamma_spectral_numerical'],
            static_weight_code_column_l1=n['integer_l1_maximum'], weight_exponents=n['weight_exponents'],
            fixed_weight_identity=n['fixed_weight_identity'], primary_by_cap=examples,
            general_reservation_bytes=price['general_reservation_bytes'].tolist(),
            argument_reservation_bytes=price['argument_reservation_bytes'],
            result_reservation_bytes=price['result_reservation_bytes'].tolist(),
            capacity_legal=price['capacity_legal'].tolist(),
            source_quantization_elements=price['source_quantization_elements'],
            source_norm_elements=price['source_norm_elements'],
            source_quantization_read_bytes=price['source_quantization_read_bytes'],
            candidate_write_bytes=price['candidate_write_bytes'],
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest())
        report['cases'].append(record)
        if p['network'] == 'sana':
            sana_costs.append(price['issue_cost'][0, :, :, 3, 0])
            sana_program.append(price['extra_pe_program_bytes'][0, :, :, 3, 0])
            sana_setups.append(price['extra_tile_setups'][0, :, :, 3, 0])
        rows_checked += error.size; prefixes_checked += out['accepted_by_prefix'].size
        print(json.dumps(dict(case=index, primary_low=bool(selected[0, 1, 1, 3, 0, 1]),
                              primary_issue=float(price['issue_cost'][0, 1, 1, 3, 0, 1]))), flush=True)
    mean_cost = np.stack(sana_costs).mean(axis=0)
    mean_program = np.stack(sana_program).mean(axis=0)
    mean_setup = np.stack(sana_setups).mean(axis=0)
    baseline = report['cases'][2]['layout']['baseline_issues']
    report['sana_unweighted_controls'] = dict(
        scope='six selected groups; no claim about unknown groups or full-model call distribution',
        primary_cost=float(mean_cost[1, 1, 1]), mean_issue_prices=mean_cost.tolist(),
        paid_sensitivity=[dict(programming_price=w, setup_price=s,
            mean_prices=(mean_cost[..., None] + w * mean_program / (baseline * 256) + s * mean_setup / baseline).tolist())
            for w in report['programming_prices'] for s in report['setup_prices']])
    for z in (iz, cz, pz, gz, nz):
        z.close()
    report.update(status='complete', row_candidate_values=rows_checked,
                  prefix_decisions=prefixes_checked, downloaded_parameter_bytes=0)
    save_report(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
