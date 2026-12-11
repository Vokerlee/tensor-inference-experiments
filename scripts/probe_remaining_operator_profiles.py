"""Weight-only remaining-operator certificates on existing complete products.

Static exact Gram preparation is declared and paid once per weight, not a live
activation GEMM. Natural and weight-only greedy orders are fixed without inputs.
Spectral values remain unpaid numerical controls. Native finite gates and final
network/task/energy behavior are not validated by these FP64 diagnostics.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import numpy as np

from array_evidence_audit import array_identity
from bounded_remote_parameters import cached_tensor, download_cases
from column_query_screen import paid_costs, resource_plan
from experiment_evidence import source_provenance, save_report
from full_operator_geometry import reconstruct_w8
from probe_norm_probe_sampling import capsule
from remaining_operator_profiles import BOUNDS, BUDGETS, ORDERS, certificates, exact_integer_gram, first_certificate_controller, weight_profiles


def math_ceil(value, block):
    return (value + block - 1) // block


ROOT = Path(__file__).resolve().parents[1]
PARENTS = ('2026-12-11-full-output-inputs', '2026-12-11-column-query-screen',
           '2026-12-11-useful-row-queries', '2026-12-11-full-output-opportunity')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, 'remaining_operator_profiles.py',
        'column_query_screen.py', 'bounded_remote_parameters.py', 'full_operator_geometry.py',
        'probe_norm_probe_sampling.py', 'experiment_evidence.py', 'array_evidence_audit.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    parents = [capsule(name) for name in PARENTS]
    inputs = parents[0][0]; iz, cz, rz, gz = [z for _, z in parents]
    column, rows, prior = [json.loads(z.read('report.json')) for z in (cz, rz, gz)]
    parameters = download_cases(inputs['weight_selection'], args.transient_cache)
    assert parameters == prior['parameters']
    report = dict(status='running', scope=__doc__, **provenance, weights=[], cases=[],
        parent_capsules={n: m['capsule_sha256'] for n, (m, _) in zip(PARENTS, parents, strict=True)},
        parameters=parameters, orders=ORDERS, bounds=BOUNDS, budgets=BUDGETS,
        denominators=['queried_panels_only', 'full_reference_oracle'],
        primary=dict(mode=0, order=0, bound=1, budget=3, denominator=0, queried_panels=1),
        profile_preparation='once per immutable W8; no activation calibration or live Gram product',
        spectral_metadata_is_unpaid_numerical_control=True,
        exact_metadata_does_not_certify_finite_gate=True, native_or_final_task_or_energy_validated=False,
        new_model_execution=False, unsampled_groups_replicated=False, bias_included=False,
        reference_scope='homogeneous fixed-W8 linear products; shared bias changes denominator and kernel roundoff',
        programming_prices=[0., .1, 1.], setup_prices=[0., 128.])
    cache = {}; total_gram_entries = total_decisions = 0
    for wi, spec in enumerate(inputs['weight_selection']['cases']):
        started = time.perf_counter()
        original = cached_tensor(args.transient_cache, spec, parameters['cases'][wi], 'weight')
        weight, exponents = reconstruct_w8(original.reshape(original.shape[0], -1))
        gram, proof = exact_integer_gram(weight, exponents)
        gram_time = time.perf_counter() - started
        started = time.perf_counter()
        profile = weight_profiles(gram, proof['common_exponent'])
        profile_time = time.perf_counter() - started
        filename = f'weight{wi:02d}.npz'
        np.savez_compressed(args.output / filename, **profile)
        panels = len(profile['order'][0])
        report['weights'].append(dict(index=wi, weight_key=spec['weight_key'], shape=list(weight.shape),
            exponents=exponents, fixed_weight_identity=array_identity(weight), proof=proof,
            integer_gram_sha256=sha256(gram.tobytes()).hexdigest(),
            descriptor_bytes_per_order=4 * (panels + 1) + 2 * panels,
            positive_query_geometry=(math_ceil(weight.shape[1], 256) / math_ceil(weight.shape[1], 128) + 1 / panels < 1),
            diagnostic_rowsum_bytes=int(profile['remaining_rowsums'].nbytes),
            host_gram_and_decode_seconds=gram_time, host_profile_and_oracle_seconds=profile_time,
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
        cache[wi] = profile
        total_gram_entries += gram.size
        print(json.dumps(dict(weight=wi, integer_gram_entries=int(gram.size), proof=proof)), flush=True)
    sana_costs = []; sana_program = []; sana_setup = []; sana_adaptive = []; sana_adaptive_program = []; sana_adaptive_setup = []
    for spec, old, row in zip(inputs['cases'], column['cases'], rows['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']; profile = cache[wi]
        assert old['index'] == row['index'] == index
        assert report['weights'][wi]['fixed_weight_identity'] == row['fixed_weight_identity'] == old['fixed_weight_identity']
        assert report['weights'][wi]['exponents'] == row['weight_exponents']
        assert profile['gamma_exact'][0, 0] == row['gamma_gershgorin']
        with np.load(io.BytesIO(cz.read(old['statistics'])), allow_pickle=False) as a:
            error = a['panel_error_squared'].copy(); reference = a['panel_reference_squared'].copy()
        with np.load(io.BytesIO(rz.read(row['statistics'])), allow_pickle=False) as a:
            d2 = a['residual_norm_squared'].copy()
        out = certificates(error, reference, d2, profile)
        plan = resource_plan(old['layout']['shape'], old['layout']['full_rows'])
        selected = out['accepted_by_prefix'][..., 1:]
        price = paid_costs(plan, selected)
        adaptive = first_certificate_controller(out['accepted_by_prefix'], price['enabled'], price['issue_cost'])
        take = np.maximum(0, adaptive['queried_panels'] - 1)[..., None, None]
        adaptive_program = np.take_along_axis(price['extra_pe_program_bytes'], take, axis=-2)[..., 0, :]
        adaptive_setup = np.take_along_axis(price['extra_tile_setups'], take, axis=-2)[..., 0, :]
        filename = f'case{index:02d}.npz'
        np.savez_compressed(args.output / filename, **out, selected_decisions=selected,
            adaptive_first_accepted=adaptive['first_accepted'], adaptive_queried_panels=adaptive['queried_panels'],
            adaptive_issue_cost=adaptive['issue_cost'], adaptive_extra_pe_program_bytes=adaptive_program,
            adaptive_extra_tile_setups=adaptive_setup,
            **{name: value for name, value in price.items() if isinstance(value, np.ndarray)})
        examples = []
        for order, label in enumerate(ORDERS):
            for b, bound in enumerate(BOUNDS):
                valid = np.flatnonzero(out['accepted_by_prefix'][0, order, b, 3, 0])
                examples.append(dict(order=label, bound=bound, minimum_queries=None if not len(valid) else int(valid[0]),
                    fixed_issue_prices=price['issue_cost'][0, order, b, 3, 0].tolist(),
                    adaptive_accepted=bool(adaptive['first_accepted'][0, order, b, 3, 0]),
                    adaptive_queries=int(adaptive['queried_panels'][0, order, b, 3, 0]),
                    adaptive_issue_price=float(adaptive['issue_cost'][0, order, b, 3, 0])))
        report['cases'].append(dict(index=index, weight_index=wi, network=old['network'], layer=old['layer'], layout=plan,
            primary_examples=examples, source_quantization_elements=plan['shape'][0] * plan['shape'][1],
            static_descriptor_bytes=report['weights'][wi]['descriptor_bytes_per_order'],
            adaptive_order_scope='common weight-only order; group query prefixes are nested; at most two formats per panel',
            statistics=filename, statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest()))
        if old['network'] == 'sana':
            sana_costs.append(price['issue_cost'][0, :, :, 3, 0]); sana_program.append(price['extra_pe_program_bytes'][0, :, :, 3, 0]); sana_setup.append(price['extra_tile_setups'][0, :, :, 3, 0]); sana_adaptive.append(adaptive['issue_cost'][0, :, :, 3, 0]); sana_adaptive_program.append(adaptive_program[0, :, :, 3, 0]); sana_adaptive_setup.append(adaptive_setup[0, :, :, 3, 0])
        total_decisions += out['accepted_by_prefix'].size
        print(json.dumps(dict(case=index, nearest_examples=examples)), flush=True)
    mc = np.stack(sana_costs).mean(axis=0); mp = np.stack(sana_program).mean(axis=0); ms = np.stack(sana_setup).mean(axis=0)
    baseline = report['cases'][2]['layout']['baseline_issues']
    report['sana_unweighted_controls'] = dict(scope='six saved groups; no whole-call population law',
        primary_issue=float(mc[0, 1, 0]), fixed_issue_prices=mc.tolist(),
        adaptive_issue_prices=np.stack(sana_adaptive).mean(axis=0).tolist(),
        adaptive_paid_sensitivity=[dict(programming_price=w, setup_price=s,
            mean_prices=(np.stack(sana_adaptive).mean(axis=0)[..., None] +
                w * np.stack(sana_adaptive_program).mean(axis=0) / (baseline * 256) +
                s * np.stack(sana_adaptive_setup).mean(axis=0) / baseline).tolist())
            for w in report['programming_prices'] for s in report['setup_prices']],
        paid_sensitivity=[dict(programming_price=w, setup_price=s,
            mean_prices=(mc[..., None] + w * mp / (baseline * 256) + s * ms / baseline).tolist())
            for w in report['programming_prices'] for s in report['setup_prices']])
    for z in (iz, cz, rz, gz):
        z.close()
    report.update(status='complete', integer_gram_entries=total_gram_entries, prefix_decisions=total_decisions)
    save_report(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
