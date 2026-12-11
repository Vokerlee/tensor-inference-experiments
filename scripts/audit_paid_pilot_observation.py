"""Independent scalar replay of every saved pilot event and resource counter.

Does not import the producer, its policy, gate, layout or cost implementation.
All parent capsules and source identities are authenticated. Calibration and
native observations are inherited evidence, not newly reproduced here.
"""

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    p = ROOT / 'reports/statistics' / name
    manifest = json.loads((p / 'manifest.json').read_text())
    raw = (p / 'evidence.zip').read_bytes()
    assert sha256(raw).hexdigest() == manifest['capsule_sha256']
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert set(archive.namelist()) == set(manifest['members'])
    for member, identity in manifest['members'].items():
        assert sha256(archive.read(member)).hexdigest() == identity
    assert json.loads(archive.read('audit.json'))['status'] == 'passed'
    return manifest, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    raw = (args.directory / 'report.json').read_bytes(); report = json.loads(raw)
    assert report['status'] == 'complete' and report['fixed_count'] == 63 and report['banks'] == 16
    assert report['pilot_rows'] == [1, 2, 4, 8] and report['aggressiveness'] == [.25, .5, 1., 2., 4.]
    assert report['budgets'] == [.005, .01, .02, .05] and report['gate_risk'] == .002 and report['gate_split'] == .5
    assert report['primary'] == dict(candidate=0, scope=1, budget=3, pilot_rows=0, aggressiveness=2)
    assert report['no_new_weights_or_models_or_inference'] and not report['other_groups_replicated']
    for name, identity in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == identity
    names = ('2026-12-11-exact-residual-observation', '2026-12-11-paired-probe-native',
             '2026-12-11-paired-probe-sampling')
    parents = [load(name) for name in names]
    for name, (manifest, _) in zip(names, parents, strict=True):
        assert manifest['capsule_sha256'] == report['parent_capsules'][name]
    dz, nz, pz = [z for _, z in parents]
    dr, nr, pr = [json.loads(z.read('report.json')) for z in (dz, nz, pz)]
    events = counters = 0
    sana_costs, sana_programs, sana_setups = [], [], []
    for record, d, n, p in zip(report['cases'], dr['cases'], nr['cases'], pr['cases'], strict=True):
        index = d['index']; assert record['index'] == n['index'] == p['index'] == index
        shape = d['matrix_shape']; m, k, columns = shape
        scope_rows = d['full_invocation_rows'] or m
        groups = scope_rows // m; kh = (k + 127) // 128; kl = (k + 255) // 256; panels = (columns + 127) // 128
        bank_bytes = 4 * 63 * k; weight_bytes = 2 * columns * k
        arg_high = bank_bytes + 5 * m * k
        arg_low = bank_bytes + 3 * m * k + 256 * k
        result = 2 * scope_rows * 126 * 4
        general = 5 * scope_rows * k + 3 * columns * k + 4 * scope_rows * columns + bank_bytes + result + groups * 64 + 63 * columns
        plan = record['layout']
        for field, value in dict(shape=shape, scope_rows=scope_rows, groups=groups,
                prepared_bank_bytes=bank_bytes, high_arguments_bytes=arg_high,
                low_arguments_bytes=arg_low, result_observer_bytes=result,
                general_reservation_bytes=general, k_high=kh, k_low=kl, n_panels=panels).items():
            assert plan[field] == value
        legal = max(arg_high, arg_low) <= 2 * 1024 ** 2 and result <= 2 * 1024 ** 2 and general <= 64 * 1024 ** 2
        assert plan['capacity_legal'] == legal and not plan['other_groups_observed']
        enabled = legal and 63 / scope_rows + 2 / panels + kl / kh < 1
        assert record['fixed_counters'] == dict(
            general_to_argument_bank_bytes=bank_bytes / groups if enabled else 0.,
            general_to_argument_extra_weight_bytes=[k * columns / groups, (2 if groups > 1 else 1) * k * columns / groups] if enabled else [0., 0.],
            coefficient_metadata_elements=126 * k / groups if enabled else 0.)
        table = pr['calibration_tables'][str(p['union_groups'])]
        with np.load(io.BytesIO(nz.read(n['statistics'])), allow_pickle=False) as a:
            errors = a['native_error_observations'].copy()
            reference = a['native_reference_observations'].copy()
            yr = a['reference_radii'][:, 62].copy()
        with np.load(io.BytesIO(dz.read(d['statistics'])), allow_pickle=False) as a:
            for j, mode in enumerate(a['direct_modes']):
                errors[int(mode)] = a['direct_error_observations'][j]
            er = a['routed_error_radii'][:, 1, :, 62].copy()
        stats = (args.directory / record['statistics']).read_bytes()
        assert sha256(stats).hexdigest() == record['statistics_sha256']
        with np.load(io.BytesIO(stats), allow_pickle=False) as archive:
            saved = {name: archive[name] for name in archive.files}
            assert saved['full_gate'].shape == (4, 2, 4, 4, 5, 16)
            primary_counts = np.zeros((4, 2, 4), dtype=int)
            for mode in range(4):
                for scope in range(2):
                    ell, upper = table[scope][0][2][62]
                    for bi, epsilon in enumerate(report['budgets']):
                        for pi, rows in enumerate(report['pilot_rows']):
                            for ai, aggressiveness in enumerate(report['aggressiveness']):
                                for b in range(16):
                                    key = (mode, scope, bi, pi, ai, b)
                                    # Scalar sums use independent flattening/ordering, with
                                    # ample old-bank margins; no new native gate claim.
                                    e = errors[mode, b].astype(float); y = reference[b].astype(float)
                                    en = math.sqrt(float(np.square(e).sum()))
                                    yn = math.sqrt(float(np.square(y).sum()))
                                    full = yn > yr[b] and (en + er[mode, b]) * math.sqrt(upper) <= epsilon * (yn - yr[b]) * math.sqrt(ell)
                                    ep = float(np.square(e[:rows]).sum()); yp = float(np.square(y[:rows]).sum())
                                    acquire = enabled and yp > 0 and ep <= aggressiveness * epsilon ** 2 * ell / upper * yp
                                    low = bool(full and acquire)
                                    assert bool(saved['full_gate'][key]) == full
                                    assert bool(saved['acquire'][key]) == acquire
                                    assert bool(saved['served_low'][key]) == low
                                    if pi == 0 and ai == 0:
                                        primary_counts[mode, scope, bi] += full
                                    observed_rows = (rows + (m - rows) * acquire) if enabled else 0
                                    prep = 63 * kh * panels / groups if enabled else 0
                                    main = m * panels * (kl if low else kh)
                                    observer = 2 * kh * observed_rows
                                    expect = dict(issue_cost=(main + observer + prep) / (m * panels * kh),
                                        observer_lhs_bytes=observer * 256, observer_rows=observed_rows,
                                        fp32_return_bytes=(main + observer + prep) * 512,
                                        quantization_elements=k * observed_rows,
                                        general_to_argument_source_bytes=6 * k * observed_rows + m * k * (1 if low else 2),
                                        general_candidate_write_bytes=3 * k * observed_rows,
                                        source_statistic_groups=((k + 255) // 256) * observed_rows,
                                        norm_square_elements=126 * observed_rows)
                                    for field, value in expect.items():
                                        assert math.isclose(float(saved[field][key]), value, rel_tol=1e-14, abs_tol=1e-14), (index, key, field)
                                        counters += 1
                                    extra_mix = weight_bytes / groups if groups > 1 else 0
                                    local = weight_bytes / groups + bank_bytes * (1 + acquire)
                                    batch = (weight_bytes + bank_bytes * (1 + acquire)) / groups
                                    batch_upper = (weight_bytes + bank_bytes * (2 if groups > 1 else 1 + acquire)) / groups + extra_mix
                                    pe = [[local, local + extra_mix], [batch, batch_upper]] if enabled else [[0., 0.], [0., 0.]]
                                    prep_setup = kh * panels / groups
                                    mix_setup = kh * panels / groups if groups > 1 else 0
                                    ls = kh * (1 + acquire) + prep_setup
                                    bs = kh * (1 + acquire) / groups + prep_setup
                                    bu = kh * (2 if groups > 1 else 1 + acquire) / groups + prep_setup + mix_setup
                                    setups = [[ls, ls + mix_setup], [bs, bu]] if enabled else [[0., 0.], [0., 0.]]
                                    np.testing.assert_array_equal(saved['extra_pe_program_bytes'][key], pe)
                                    np.testing.assert_array_equal(saved['extra_tile_setups'][key], setups)
                                    events += 1; counters += 8
            np.testing.assert_array_equal(primary_counts, record['full_gate_admissions'])
            for name in ('issue_cost', 'extra_pe_program_bytes', 'extra_tile_setups'):
                np.testing.assert_allclose(saved[name].mean(axis=5), record['sensitivity_summary'][name], rtol=1e-14, atol=1e-14)
            for name, field in (('acquire', 'acquisition_counts'), ('served_low', 'served_low_counts')):
                np.testing.assert_array_equal(saved[name].sum(axis=5), record['sensitivity_summary'][field])
            if record['network'] == 'sana':
                sana_costs.append(saved['issue_cost'][0, 1, 3].mean(axis=-1))
                sana_programs.append(saved['extra_pe_program_bytes'][0, 1, 3].mean(axis=2))
                sana_setups.append(saved['extra_tile_setups'][0, 1, 3].mean(axis=2))
            for mode, summary in enumerate(record['primary']):
                key = (mode, 1, 3, 0, 2)
                full = saved['full_gate'][key]; b = saved['acquire'][key]; low = saved['served_low'][key]
                assert summary['full_admitted'] == int(full.sum())
                assert summary['acquired'] == int(b.sum()) and summary['served_low'] == int(low.sum())
                assert summary['admissions_lost_to_acquisition_or_geometry'] == int((full & ~b).sum())
                assert math.isclose(summary['mean_issue_cost'], float(saved['issue_cost'][key].mean()), rel_tol=1e-14)
                always = 63 / scope_rows + 2 / panels + np.where(full, kl / kh, 1)
                geometry_only = always if enabled else np.ones(16)
                assert math.isclose(summary['mean_geometry_only_cost'], float(geometry_only.mean()), rel_tol=1e-14)
                assert math.isclose(summary['mean_always_observe_cost'], float(always.mean()), rel_tol=1e-14)
                assert math.isclose(summary['offline_acquisition_oracle_cost'], float(np.minimum(1, always).mean()), rel_tol=1e-14)
                for grid in summary['paid_price_sensitivity']:
                    paid = saved['issue_cost'][key][:, None, None] + grid['programming_price'] * saved['extra_pe_program_bytes'][key] / (m * kh * panels * 256) + grid['setup_cycles'] * saved['extra_tile_setups'][key] / (m * kh * panels)
                    np.testing.assert_allclose(paid.mean(axis=0), grid['mean_cost_by_schedule_bound'], rtol=1e-14, atol=1e-14)
    summary = report['sana_unweighted_saved_groups']
    costs = np.stack(sana_costs).mean(axis=0)
    programs = np.stack(sana_programs).mean(axis=0)
    setups = np.stack(sana_setups).mean(axis=0)
    for values, name in ((costs, 'mean_issue_cost_by_pilot_multiplier'),
                         (programs, 'mean_extra_program_bytes_by_pilot_multiplier'),
                         (setups, 'mean_extra_setups_by_pilot_multiplier')):
        np.testing.assert_allclose(values, summary[name], rtol=1e-14, atol=1e-14)
    best = np.unravel_index(costs.argmin(), costs.shape)
    assert summary['posthoc_best_sensitivity'] == dict(pilot_rows=report['pilot_rows'][best[0]],
        aggressiveness=report['aggressiveness'][best[1]], issue_cost=float(costs[best]))
    assert summary['primary_cost'] == float(costs[0, 2])
    assert len(summary['paid_sensitivity']) == 12
    for row in summary['paid_sensitivity']:
        paid = costs[..., None, None] + row['programming_price'] * programs / (16 * 23 * 9 * 256) + row['setup_cycles'] * setups / (16 * 23 * 9)
        np.testing.assert_allclose(paid, row['costs_by_pilot_multiplier_schedule_bound'], rtol=1e-14, atol=1e-14)
    for _, z in parents:
        z.close()
    assert events == report['acquisition_events'] == report['full_gate_events']
    audit = dict(status='passed', source='independent scalar decisions and resource arithmetic; no policy helpers',
        report_sha256=sha256(raw).hexdigest(), cases=len(report['cases']), events_replayed=events,
        counter_values_replayed=counters, parent_capsules=report['parent_capsules'],
        native_device_or_risk_or_full_call_population_validated=False)
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
