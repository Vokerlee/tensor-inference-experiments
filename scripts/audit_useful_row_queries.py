"""Independent row-cap, prefix-certificate, cached-reuse and traffic replay.

No new policy/gate/cost helper is imported. Source reconstruction uses the
older independent scalar quantizer. Existing products/metadata are inherited
hash-bound evidence, not newly reproduced native device computations.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from audit_norm_probe_sampling import reconstruct, source_and_words


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    p = ROOT / 'reports/statistics' / name
    manifest = json.loads((p / 'manifest.json').read_text())
    raw = (p / 'evidence.zip').read_bytes()
    assert sha256(raw).hexdigest() == manifest['capsule_sha256']
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert set(archive.namelist()) == set(manifest['members'])
    for name, identity in manifest['members'].items():
        assert sha256(archive.read(name)).hexdigest() == identity
    return manifest, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    raw = (args.directory / 'report.json').read_bytes(); report = json.loads(raw)
    assert report['status'] == 'complete' and report['no_new_weights_models_inference']
    assert not report['full_call_population_replicated'] and not report['native_gate_or_served_kernels_validated']
    assert report['caps'] == ['range_integer_l1', 'residual_integer_l1', 'residual_gershgorin', 'residual_spectral_oracle', 'maximum_error_oracle', 'exact_error_oracle']
    assert report['orders'] == ['capture_order', 'descending_source_norm', 'query_gain_oracle']
    assert report['budgets'] == [.005, .01, .02, .05]
    for name, identity in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == identity
    names = ('2026-12-11-full-output-inputs', '2026-12-11-norm-probe-sampling',
        '2026-12-11-paired-probe-sampling', '2026-12-11-full-output-opportunity', '2026-12-11-paired-probe-native')
    parents = [load(name) for name in names]
    for name, (m, _) in zip(names, parents, strict=True):
        assert m['capsule_sha256'] == report['parent_capsules'][name]
    iz, cz, pz, gz, nz = [z for _, z in parents]
    cr, pr, gr, nr = [json.loads(z.read('report.json')) for z in (cz, pz, gz, nz)]
    sana_costs = []; sana_program = []; sana_setups = []
    row_values = decisions = counters = 0
    for record, spec, c, p, g, n in zip(report['cases'], parents[0][0]['cases'], cr['cases'], pr['cases'], gr['cases'], nr['cases'], strict=True):
        index = record['index']; assert all(v['index'] == index for v in (spec, c, p, g, n))
        x = source_and_words(np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False))
        with np.load(io.BytesIO(cz.read(c['statistics'])), allow_pickle=False) as a:
            z = a['candidate_outputs'].copy()
        with np.load(io.BytesIO(pz.read(p['statistics'])), allow_pickle=False) as a:
            y = a['reference_output'].copy()
        data = (args.directory / record['statistics']).read_bytes()
        assert sha256(data).hexdigest() == record['statistics_sha256']
        with np.load(io.BytesIO(data), allow_pickle=False) as a:
            saved = {name: a[name] for name in a.files}
        e = np.sum((z - y) ** 2, axis=-1); ref = np.sum(y * y, axis=-1); xn = np.sum(x * x, axis=-1)
        np.testing.assert_array_equal(e, saved['error_squared']); np.testing.assert_array_equal(ref, saved['reference_squared'])
        np.testing.assert_array_equal(xn, saved['source_norm_squared'])
        m, k, columns = p['matrix_shape']; scope = p['full_invocation_rows'] or m
        groups = scope // m; kh = (k + 127) // 128; kl = (k + 255) // 256; panels = (columns + 127) // 128
        ratio = kl / kh; cutoff = max(q for q in range(1, m) if ratio + q / m < 1)
        queries = [1, min(cutoff, (m + 7) // 8), min(cutoff, (m + 3) // 4), cutoff]
        plan = record['layout']; assert plan['queries'] == queries and plan['groups'] == groups
        assert plan['full_rows'] == p['full_invocation_rows'] and plan['baseline_issues'] == m * kh * panels
        scales = [F(2) ** exponent for exponent in n['weight_exponents']]
        row_cap = F(0)
        for group, scale in enumerate(scales):
            row_cap += min(256, k - 256 * group) * 127 * scale
        gamma = n['integer_l1_maximum'] * max(scales) * row_cap
        assert record['gamma_integer_l1'] == [str(gamma.numerator), str(gamma.denominator)]
        d2s = []; ranges = []
        for mode in range(4):
            q = reconstruct(x, None if mode == 0 else 112000 + 100 * index + mode, source=True)
            d2 = np.sum((q - x) ** 2, axis=-1); d2s.append(d2)
            range2 = []
            for row in x:
                bound = F(0)
                for first in range(0, k, 256):
                    block = row[first:first + 256]
                    maximum = max(abs(float(value)) for value in block)
                    exponent = math.ceil(math.log2(maximum / 127)) if maximum else 0
                    bound += len(block) * F(2) ** (2 * exponent) * (F(1, 4) if mode == 0 else 1)
                range2.append(float(bound))
            ranges.append(range2)
        np.testing.assert_array_equal(d2s, saved['residual_norm_squared'])
        np.testing.assert_array_equal(ranges, saved['grid_range_squared'])
        upper = np.stack((np.asarray(ranges) * float(gamma), np.asarray(d2s) * float(gamma),
            np.asarray(d2s) * g['gamma_gershgorin'], np.asarray(d2s) * g['gamma_spectral_numerical'],
            np.broadcast_to(np.max(e, axis=1)[:, None], e.shape), e), axis=1)
        np.testing.assert_array_equal(upper, saved['cap_squared'])
        for mode in range(4):
            for cap in range(6):
                assert np.all(upper[mode, cap] >= e[mode] * (1 - 1e-12))
                for oi in range(3):
                    for bi, eps in enumerate(report['budgets']):
                        gains = upper[mode, cap] - e[mode] + eps * eps * ref
                        if oi == 0:
                            order = list(range(m))
                        elif oi == 1:
                            order = sorted(range(m), key=lambda j: -float(xn[j]))
                        else:
                            order = sorted(range(m), key=lambda j: (-float(gains[j]), -int(ref[j] > 0), j))
                        key = (mode, cap, oi, bi)
                        np.testing.assert_array_equal(order, saved['orders'][key])
                        for count in range(m + 1):
                            observed = order[:count]; rest = order[count:]
                            u = float(e[mode, observed].sum() + upper[mode, cap, rest].sum())
                            l = float(ref[observed].sum())
                            assert math.isclose(u, float(saved['upper_by_prefix'][key + (count,)]), rel_tol=1e-11, abs_tol=1e-11)
                            assert math.isclose(l, float(saved['lower_by_prefix'][key + (count,)]), rel_tol=1e-13, abs_tol=1e-13)
                            for den in range(2):
                                yl = l if den == 0 else float(ref.sum())
                                selected = yl > 0 and u <= eps * eps * yl
                                assert selected == bool(saved['accepted_by_prefix'][key + (den, count)]), (index, key, den, count)
                                decisions += 1
        selected = np.take(saved['accepted_by_prefix'], queries, axis=-1)
        np.testing.assert_array_equal(selected, saved['selected_decisions'])
        issue = np.empty(selected.shape)
        issued = np.empty(selected.shape, dtype=np.int64)
        source = np.empty(selected.shape)
        for j, q in enumerate(queries):
            issued[..., j] = np.where(selected[..., j], (m * kl + q * kh) * panels, (m * kh + q * kl) * panels)
            issue[..., j] = issued[..., j] / (m * kh * panels)
            source[..., j] = k * (3 * q + (m - q) * np.where(selected[..., j], 1, 2))
        np.testing.assert_array_equal(issue, saved['issue_cost'])
        np.testing.assert_array_equal(source, saved['general_to_argument_source_bytes'])
        w = 2 * columns * k
        program = np.broadcast_to([2 * w / groups, (3 if groups > 1 else 2) * w / groups], selected.shape + (2,))
        setups0 = np.where(selected, 2 * kl, kh + kl) * panels / groups
        setups1 = np.full(selected.shape, (kh + 2 * kl) * panels / groups) if groups > 1 else setups0
        setups = np.stack((setups0, setups1), axis=-1)
        np.testing.assert_array_equal(program, saved['extra_pe_program_bytes'])
        np.testing.assert_array_equal(setups, saved['extra_tile_setups'])
        np.testing.assert_array_equal(issued * 256, saved['lhs_issue_bytes'])
        np.testing.assert_array_equal(issued * 512, saved['fp32_return_bytes'])
        reservation = np.array([3 * scope * k + 3 * columns * k + 4 * scope * columns + 8 * q * groups * columns + 64 * scope for q in queries])
        result = np.array([max(2 * q * groups * 128 * 4, scope * 128 * 4) for q in queries])
        arguments = 3 * m * k + 256 * k
        legal = (arguments <= 2 * 1024 ** 2) & (result <= 2 * 1024 ** 2) & (reservation <= 64 * 1024 ** 2)
        np.testing.assert_array_equal(reservation, saved['general_reservation_bytes'])
        np.testing.assert_array_equal(result, saved['result_reservation_bytes'])
        np.testing.assert_array_equal(legal, saved['capacity_legal'])
        assert record['argument_reservation_bytes'] == arguments
        assert record['source_quantization_elements'] == m * k and record['source_norm_elements'] == 2 * m * k
        assert record['source_quantization_read_bytes'] == 2 * m * k and record['candidate_write_bytes'] == m * k
        for cap, example in enumerate(record['primary_by_cap']):
            valid = np.flatnonzero(saved['accepted_by_prefix'][0, cap, 1, 3, 0])
            assert example['minimum_source_order_queries'] == (None if not len(valid) else int(valid[0]))
            np.testing.assert_array_equal(example['queried_reference_decisions'], selected[0, cap, :, 3, 0])
            np.testing.assert_array_equal(example['queried_reference_issue_prices'], issue[0, cap, :, 3, 0])
            np.testing.assert_array_equal(example['full_reference_oracle_decisions'], selected[0, cap, :, 3, 1])
        if record['network'] == 'sana':
            sana_costs.append(issue[0, :, :, 3, 0]); sana_program.append(program[0, :, :, 3, 0]); sana_setups.append(setups[0, :, :, 3, 0])
        row_values += e.size; counters += issue.size * 8
    mean_cost = np.stack(sana_costs).mean(axis=0); mean_program = np.stack(sana_program).mean(axis=0); mean_setup = np.stack(sana_setups).mean(axis=0)
    summary = report['sana_unweighted_controls']
    np.testing.assert_array_equal(mean_cost, summary['mean_issue_prices'])
    assert summary['primary_cost'] == float(mean_cost[1, 1, 1])
    assert len(summary['paid_sensitivity']) == 12
    for row in summary['paid_sensitivity']:
        value = mean_cost[..., None] + row['programming_price'] * mean_program / (16 * 23 * 9 * 256) + row['setup_price'] * mean_setup / (16 * 23 * 9)
        np.testing.assert_array_equal(value, row['mean_prices'])
    for _, z in parents:
        z.close()
    assert row_values == report['row_candidate_values'] and decisions == report['prefix_decisions']
    audit = dict(status='passed', report_sha256=sha256(raw).hexdigest(), cases=8,
        row_candidate_values=row_values, prefix_decisions=decisions, counter_values=counters,
        scope='independent scalar prefix/complement replay; inherited real-product metadata; no native gate/device/task/energy guarantee')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()
