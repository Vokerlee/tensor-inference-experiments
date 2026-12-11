"""Independent panel partition, certificate, subset-oracle and hardware replay.

No new policy/cost implementation is imported. Saved FP64 products and the
previous row-cap metadata are inherited hash-bound evidence.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
from itertools import combinations
import json
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    p = ROOT / 'reports/statistics' / name
    manifest = json.loads((p / 'manifest.json').read_text())
    data = (p / 'evidence.zip').read_bytes()
    assert sha256(data).hexdigest() == manifest['capsule_sha256']
    z = zipfile.ZipFile(io.BytesIO(data)); assert set(z.namelist()) == set(manifest['members'])
    for name, identity in manifest['members'].items():
        assert sha256(z.read(name)).hexdigest() == identity
    assert json.loads(z.read('audit.json'))['status'] == 'passed'
    return manifest, z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    raw = (args.directory / 'report.json').read_bytes(); report = json.loads(raw)
    assert report['status'] == 'complete' and report['no_new_weights_models_inference']
    assert not report['full_invocation_population_observed'] and report['no_division_of_global_caps_among_panels']
    assert report['total_caps'] == [True, True, True, False, False, False, False]
    assert report['orders'] == ['capture_order', 'best_certificate_oracle']
    assert report['budgets'] == [.005, .01, .02, .05]
    for name, identity in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == identity
    names = ('2026-12-11-useful-row-queries', '2026-12-11-paired-probe-sampling', '2026-12-11-norm-probe-sampling')
    parents = [load(name) for name in names]
    for name, (m, _) in zip(names, parents, strict=True):
        assert m['capsule_sha256'] == report['parent_capsules'][name]
    rz, pz, cz = [z for _, z in parents]
    rr, pr, cr = [json.loads(z.read('report.json')) for z in (rz, pz, cz)]
    panels_checked = decisions = subsets = counters = 0
    costs = []; programs = []; setups_all = []
    for record, row, pair, candidate in zip(report['cases'], rr['cases'], pr['cases'], cr['cases'], strict=True):
        index = record['index']; assert all(c['index'] == index for c in (row, pair, candidate))
        with np.load(io.BytesIO(pz.read(pair['statistics'])), allow_pickle=False) as a:
            y = a['reference_output'].copy()
        with np.load(io.BytesIO(cz.read(candidate['statistics'])), allow_pickle=False) as a:
            z = a['candidate_outputs'].copy()
        with np.load(io.BytesIO(rz.read(row['statistics'])), allow_pickle=False) as a:
            d2 = a['residual_norm_squared'].copy()
        data = (args.directory / record['statistics']).read_bytes()
        assert sha256(data).hexdigest() == record['statistics_sha256']
        with np.load(io.BytesIO(data), allow_pickle=False) as a:
            saved = {name: a[name] for name in a.files}
        m, k, n = pair['matrix_shape']; p = (n + 127) // 128
        kh, kl = (k + 127) // 128, (k + 255) // 256
        scope = pair['full_invocation_rows'] or m; groups = scope // m
        e = np.empty((4, p)); ref = np.empty(p)
        for panel in range(p):
            first, last = 128 * panel, min(n, 128 * panel + 128)
            ref[panel] = np.square(y.T[first:last]).sum()
            e[:, panel] = np.square(z[:, :, first:last] - y[:, first:last]).sum(axis=(1, 2))
        np.testing.assert_array_equal(e, saved['panel_error_squared'])
        np.testing.assert_allclose(ref, saved['panel_reference_squared'], rtol=2e-15, atol=1e-14)
        # Use the exact same authenticated scalar energies for decision replay;
        # the transposed check above independently validates their partition.
        ref = saved['panel_reference_squared']
        gi = float(F(*map(int, row['gamma_integer_l1']))) * d2.sum(axis=1)
        gg = row['gamma_gershgorin'] * d2.sum(axis=1)
        gs = row['gamma_spectral_numerical'] * d2.sum(axis=1)
        upper = np.stack([np.repeat(v[:, None], p, axis=1) for v in (gi, gg, gs, gi, gg)] +
            [np.repeat(e.max(axis=1)[:, None], p, axis=1), e], axis=1)
        np.testing.assert_array_equal(upper, saved['cap_values'])
        for mode in range(4):
            for cap in range(7):
                for order in range(2):
                    for bi, eps in enumerate(report['budgets']):
                        gain = eps ** 2 * ref + (0 if cap < 3 else upper[mode, cap] - e[mode])
                        permutation = list(range(p)) if order == 0 else sorted(range(p), key=lambda j: (-float(gain[j]), -int(ref[j] > 0), j))
                        key = (mode, cap, order, bi)
                        np.testing.assert_array_equal(permutation, saved['orders'][key])
                        for count in range(p + 1):
                            observed, rest = permutation[:count], permutation[count:]
                            u = float(e[mode, observed].sum() + upper[mode, cap, rest].sum())
                            if cap < 3 and count < p:
                                u = float(upper[mode, cap, 0])
                            l = float(ref[observed].sum())
                            assert np.isclose(u, saved['cap_upper_by_prefix'][key + (count,)], rtol=1e-12, atol=1e-12)
                            assert np.isclose(l, saved['reference_lower_by_prefix'][key + (count,)], rtol=1e-13, atol=1e-13)
                            for den in range(2):
                                yl = l if den == 0 else float(ref.sum())
                                a = yl > 0 and u <= eps ** 2 * yl
                                assert a == bool(saved['accepted_by_prefix'][key + (den, count)]), (index, key, den, count)
                                decisions += 1
        # All panel subsets are affordable to enumerate (at most2^9).
        # Validate oracle feasibility at every cardinality for the RNE5% control.
        for cap in range(7):
            for count in range(p + 1):
                feasible = False
                for subset in combinations(range(p), count):
                    rest = [j for j in range(p) if j not in subset]
                    u = float(e[0, list(subset)].sum() + upper[0, cap, rest].sum())
                    if cap < 3 and count < p:
                        u = float(upper[0, cap, 0])
                    yl = float(ref[list(subset)].sum())
                    feasible |= yl > 0 and u <= .05 ** 2 * yl
                    subsets += 1
                assert feasible == bool(saved['accepted_by_prefix'][0, cap, 1, 3, 0, count])
        selected = saved['accepted_by_prefix'][..., 1:]
        np.testing.assert_array_equal(selected, saved['selected_decisions'])
        h = np.arange(1, p + 1)
        general = 3 * scope * k + 3 * n * k + 4 * scope * n + 8 * scope * 128 * h + 64 * scope
        k_high, k_low = kh * 128, kl * 256
        arguments, result = m * (2 * k_high + k_low) + 256 * k_low, 2 * scope * 128 * 4
        capacity = (general <= 64 * 1024 ** 2) & (arguments <= 2 * 1024 ** 2) & (result <= 2 * 1024 ** 2)
        enabled = (kl / kh + h / p < 1) & capacity
        issued_raw = m * (h * (kh + kl) + (p - h) * np.where(selected, kl, kh))
        issued = np.where(enabled, issued_raw, m * kh * p)
        np.testing.assert_array_equal(saved['issue_cost'], issued / (m * kh * p))
        np.testing.assert_array_equal(saved['raw_issue_cost'], issued_raw / (m * kh * p))
        np.testing.assert_array_equal(saved['served_low'], selected & enabled)
        high_w, low_w = 2 * k_high * 128 * p, 2 * k_low * 128 * p
        lower = np.where(selected, low_w - high_w + high_w * h / p, low_w * h / p) / groups
        high = np.zeros(selected.shape) + low_w / groups if groups > 1 else lower
        programming = np.stack((lower, high), axis=-1) * enabled[..., None]
        valid_lo = np.broadcast_to(2 * k * 128 * h / groups, selected.shape)
        valid_hi = np.zeros(selected.shape) + 2 * k * 128 * p / groups if groups > 1 else valid_lo
        valid_programming = np.stack((valid_lo, valid_hi), axis=-1) * enabled[..., None]
        sl = np.broadcast_to(kl * h / groups, selected.shape)
        su = np.zeros(selected.shape) + kl * p / groups if groups > 1 else sl
        setup = np.stack((sl, su), axis=-1) * enabled[..., None]
        padding = np.where(enabled, m * (h * (2 * (k_high - k) + k_low - k) + (p - h) * np.where(selected, k_low - k, 2 * (k_high - k))), 2 * m * p * (k_high - k))
        checks = dict(extra_pe_program_bytes=programming, valid_k_extra_pe_program_bytes=valid_programming,
            generated_argument_padding_bytes=padding, extra_tile_setups=setup,
            lhs_issue_bytes=issued * 256, fp32_return_bytes=issued * 512,
            general_to_argument_source_bytes=np.where(enabled, m * k * (3 * h + (p - h) * np.where(selected, 1, 2)), 2 * m * k * p),
            source_quantization_read_bytes=2 * m * k * enabled, candidate_write_bytes=m * k * enabled,
            source_norm_elements=2 * m * k * enabled, general_reservation_bytes=general, capacity_legal=capacity, enabled=enabled)
        for name, expected in checks.items():
            np.testing.assert_array_equal(saved[name], expected); counters += expected.size
        plan = record['layout']; assert plan['common_panel_set_per_invocation'] and plan['groups'] == groups
        assert plan['programmed_padded_weight_bytes'] == 2 * k_high * 128 * p
        assert plan['low_programmed_padded_weight_bytes'] == 2 * k_low * 128 * p
        np.testing.assert_array_equal(saved['general_to_argument_source_bytes'] + padding, saved['lhs_issue_bytes'])
        assert plan['logical_weight_bf16_bytes'] == 2 * k * n
        assert record['profitable_panel_counts'] == (np.flatnonzero(enabled) + 1).tolist()
        assert record['argument_reservation_bytes'] == arguments and record['result_reservation_bytes'] == result
        for cap, example in enumerate(record['primary_by_cap']):
            for order in range(2):
                valid = np.flatnonzero(saved['accepted_by_prefix'][0, cap, order, 3, 0])
                assert example['minimum_queries_by_order'][order] == (None if not len(valid) else int(valid[0]))
            np.testing.assert_array_equal(example['full_gate_decisions'], selected[0, cap, :, 3, 0])
            np.testing.assert_array_equal(example['served_low'], saved['served_low'][0, cap, :, 3, 0])
            np.testing.assert_array_equal(example['issue_prices'], saved['issue_cost'][0, cap, :, 3, 0])
        if pair['network'] == 'sana':
            costs.append(saved['issue_cost'][0, :, :, 3, 0]); programs.append(programming[0, :, :, 3, 0]); setups_all.append(setup[0, :, :, 3, 0])
        panels_checked += e.size
    mc = np.stack(costs).mean(axis=0); mp = np.stack(programs).mean(axis=0); ms = np.stack(setups_all).mean(axis=0)
    summary = report['sana_unweighted_controls']; np.testing.assert_array_equal(mc, summary['mean_issue_prices'])
    assert summary['primary_cost'] == float(mc[0, 0, 0])
    for row in summary['paid_sensitivity']:
        value = mc[..., None] + row['programming_price'] * mp / (16 * 23 * 9 * 256) + row['setup_price'] * ms / (16 * 23 * 9)
        np.testing.assert_array_equal(value, row['mean_prices'])
    assert panels_checked == report['panel_candidate_values'] and decisions == report['prefix_decisions']
    for _, z in parents:
        z.close()
    audit = dict(status='passed', report_sha256=sha256(raw).hexdigest(), cases=8,
        panel_candidate_values=panels_checked, prefix_decisions=decisions, oracle_subsets_checked=subsets,
        counter_values=counters, scope='independent panel/complement replay, all RNE5% subsets, integer issue and common-set programming scenarios; no device/task/energy guarantee')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
