"""Independent integer-ratio replay of source exactness, gates and costs.

No import of the new producer or count implementation. Parent observations
and bounds are hash-bound, already-audited inputs; no weight fetch is needed.
"""

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from audit_low_precision_observer import arrays
from audit_native_generic_gate import Replay, compare_words, encode, fraction, parent
from audit_observer_representations import OPS, identity, reconstruct_candidate, replay_resources


EXTRA_OPS = ('lookup_ctz7', 'zero_test', 'integer_compare', 'popcount_128')


def nearest(value):
    q, remainder = divmod(value.numerator, value.denominator)
    twice = 2 * remainder
    return q + int(twice > value.denominator or (twice == value.denominator and q % 2))


def word_value(word):
    exponent, mantissa = (word >> 7) & 255, 128 + (word & 127)
    if word & 32767 == 0:
        return F(0)
    assert 1 <= exponent <= 254
    return (-1 if word & 32768 else 1) * mantissa * F(2) ** (exponent - 134)


def finite_audit(directory, record):
    path = directory / record['statistics']
    assert sha256(path.read_bytes()).hexdigest() == record['statistics_sha256']
    with np.load(path, allow_pickle=False) as archive:
        words, masks, cases = [archive[k] for k in ('words', 'masks', 'rounding_cases')]
    expected = {0, 32768} | {s * 32768 + e * 128 + f for s in (0, 1) for e in range(1, 255) for f in range(128)}
    assert len(words) == len(expected) == 65026 and set(map(int, words)) == expected
    for wi, word in enumerate(words):
        x = word_value(int(word))
        for ei, e in enumerate((-20, 0, 20)):
            assert bool(masks[ei, wi]) == ((x / F(2) ** (e - 7)).denominator != 1)
    assert cases.shape == (4352, 6)
    assert {tuple(row[:3]) for row in cases.tolist()} == {
        (sign, mantissa, exponent) for sign in (-1, 1)
        for mantissa in range(128, 256) for exponent in range(-6, 11)}
    for sign, mantissa, exponent, q, dc, xc in cases.tolist():
        x, coarse, fine = sign * F(mantissa, 128), F(2) ** exponent, F(2) ** (exponent - 7)
        assert q == nearest(x / coarse) and dc == nearest((q * coarse - x) / fine) and xc == nearest(x / fine)
        assert dc == 128 * q - xc and abs(dc) <= 64
        assert q * coarse - x - dc * fine == xc * fine - x
    assert nearest(F(1, 2)) != 1 - nearest(F(1, 2))
    assert record['odd_translation_mutation_rejected']
    assert record['words'] == 65026 and record['predicate_cases'] == 195078 and record['rounding_cases'] == 4352
    return dict(words=65026, exact_predicate_cases=195078, exact_rounding_cases=4352)


def count_work(x, steps):
    return Counter(integer_bitop=5 * x.size, lookup_ctz7=x.size,
        integer_add=x.size + len(x) * math.ceil(x.shape[1] / 128), integer_compare=x.size,
        zero_test=x.size, popcount_128=len(x) * math.ceil(x.shape[1] / 128),
        materialized_extra_bf16_read_bytes=2 * x.size, counter_write_bytes=2 * steps.size,
        counter_step_metadata_read_bytes=4 * steps.size)


def exact_source(x, q, steps, saved, old):
    mask = np.empty(x.shape, dtype=bool)
    dc = np.empty(x.shape, dtype=np.int32)
    counts, actual = [], []
    for g, first in enumerate(range(0, x.shape[1], 256)):
        width = min(256, x.shape[1] - first)
        one, squares = [], F(0)
        for row in range(len(x)):
            fine = F(2) ** (int(steps[row, g]) - 7)
            bad = 0
            for col in range(first, first + width):
                value, candidate = fraction(x[row, col]), fraction(q[row, col])
                quantized = candidate / (128 * fine)
                assert quantized.denominator == 1 and abs(quantized) <= 127
                residual = candidate - value
                code = nearest(residual / fine)
                rounded = nearest(value / fine)
                assert code == 128 * quantized - rounded and abs(code) <= 64
                error = residual - code * fine
                assert error == rounded * fine - value
                off = (value / fine).denominator != 1
                assert off == (error != 0)
                mask[row, col], dc[row, col] = off, code
                bad += off
                squares += error * error
            one.append(bad)
        counts.append(one)
        actual.append(squares)
    counts = np.array(counts, dtype=np.uint16).T
    np.testing.assert_array_equal(mask, saved['mask'])
    np.testing.assert_array_equal(counts, saved['counts'])
    assert identity(dc) == old['residual_code_identity']
    return mask, counts, actual


def radius_replay(counts, steps, norms, actual):
    model, rho, bounds = Replay(), np.float32(0), []
    for g in range(counts.shape[1]):
        total, theoretical = np.float32(0), F(0)
        for row in range(len(counts)):
            n = int(counts[row, g])
            model.work['convert_fp32'] += 1
            value = n * F(2) ** (2 * (int(steps[row, g]) - 8))
            theoretical += value
            if n:
                term = encode(value)
                assert fraction(term) == value and np.finfo(np.float32).tiny <= term < math.inf
                model.work['scale'] += 1
                total = model.primitive('add', total, term)
        bound = model.primitive('sqrt', total)
        assert actual[g] <= theoretical <= fraction(bound) ** 2
        bounds.append(bound)
        rho = model.primitive('add', rho, model.primitive('mul', bound, norms[g]))
    model.work.update(counter_read_bytes=2 * counts.size, allowance_step_metadata_read_bytes=4 * steps.size,
                      source_weight_norm_read_bytes=4 * len(norms))
    return rho, np.array(bounds), model.work


def replay_decisions(a, p, record, old, bridge_work, kernels, budgets):
    decisions = 0
    for kind in range(2):
        for bank in range(16):
            observe = Counter(old['banks'][bank]['representations'][kind]['observation_work'])
            for bridge in range(2):
                for scope, table in enumerate(old['tables']):
                    for budget, tolerance in enumerate(budgets):
                        model = Replay()
                        upper = model.norm(p['observations'][kind, bank])[1]
                        total = model.primitive('add', upper, p['observation_radius'][kind, bank])
                        statistic = model.primitive('sqrt', model.primitive('div', model.primitive('mul', total, total), table['lower_sum']))
                        lhs = model.primitive('add', statistic, kernels[bridge])
                        eps = F(tolerance)
                        rhs = model.primitive('mul', encode(eps / (1 + eps), False), old['low_norm_bounds'][0], up=False)
                        model.work['compare'] += 1
                        pos = kind, bridge, scope, budget, bank
                        assert bool(lhs <= rhs and rhs > 0) == bool(a['accepted'][pos])
                        compare_words(np.array([lhs, rhs]), np.array([a['gate_lhs'][pos], a['gate_rhs'][pos]]))
                        work = bridge_work[bridge] + observe + model.work
                        assert sum(work.get(key, 0) for key in OPS + EXTRA_OPS) == a['runtime_primitive_operations'][pos]
                        decisions += 1
    assert np.all(~p['accepted'] | a['accepted'])
    assert record['changed_decisions'] == int(np.count_nonzero(a['accepted'] != p['accepted']))
    assert record['primary_admissions'] == a['accepted'][:, :, 1, 3].sum(axis=-1).tolist()
    return decisions


def audit_means(report, families):
    means = report['sana_controls']
    for key in ('issue_cost', 'high_issue_fraction', 'low_issue_fraction'):
        expected = np.stack([a[key] for _, a in families]).mean(axis=(0, -1))
        np.testing.assert_array_equal(expected, np.array(means[key]))
    issue = np.array(means['issue_cost'])
    work = np.stack([a['total_primitive_operations'] / r['baseline_issues'] for r, a in families]).mean(axis=(0, -1))
    for key, width in (('serialized_128_lane_controller_only', 128), ('serialized_128_lane_all_result_updates', 256)):
        np.testing.assert_array_equal(issue + work / width, np.array(means[key]))
    np.testing.assert_array_equal(issue[:, :, :, 1, 3], np.array(means['primary_issue']))
    np.testing.assert_array_equal(np.stack([a['extra_program_bytes'] for _, a in families]).mean(axis=(0, -2)),
                                  np.array(means['extra_program_bytes']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text())
    assert report['status'] == 'complete' and len(report['cases']) == 8
    finite = finite_audit(args.directory, report['finite'])
    names = ('2026-12-11-full-output-inputs', '2026-12-12-native-generic-gate', '2026-12-12-observer-representations')
    parents = [parent(name) for name in names]
    assert report['parents'] == {name: m['capsule_sha256'] for name, (m, _) in zip(names, parents, strict=True)}
    im = parents[0][0]
    iz, nz, rz = [z for _, z in parents]
    native, previous = [json.loads(z.read('report.json')) for z in (nz, rz)]
    for key in ('budgets', 'representations', 'bridges'):
        assert report[key] == previous[key]
    ground = json.loads(nz.read('audit.json'))['exact_measured_cases']
    words = decisions = 0
    families, measured = [], []
    for spec, result, old, n, oracle in zip(im['cases'], report['cases'], previous['cases'], native['cases'], ground, strict=True):
        assert spec['index'] == result['index'] == old['index'] == n['index'] == oracle['index']
        for key in ('family', 'shape', 'full_rows', 'tables', 'low_norm_bounds',
                    'baseline_issues', 'baseline_rhs_program_bytes', 'baseline_result_updates'):
            assert result[key] == old[key]
        raw = np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False).astype(np.float32)
        bits = raw.view(np.uint32)
        x = (((bits + np.uint32(32767) + ((bits >> 16) & 1)) >> 16) << 16).view(np.float32)
        p = arrays(rz, old)
        path = args.directory / result['statistics']
        assert sha256(path.read_bytes()).hexdigest() == result['statistics_sha256']
        with np.load(path, allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
        q, se = reconstruct_candidate(x)
        assert identity(q) == n['native_candidate_identity']
        np.testing.assert_array_equal(se, a['source_step_exponents'])
        mask, counts, actual = exact_source(x, q, se, a, old)
        rho, blocks, radius_work = radius_replay(counts, se, n['receiving_bridge']['weight_norm_up']['256'], actual)
        compare_words(blocks, a['source_block_bounds'])
        compare_words(np.array(rho), a['source_radius'])
        used = min(float(p['source_radius']), float(rho))
        compare_words(np.array(used), a['used_source_radius'])
        work = count_work(x, se) + radius_work + Counter(compare=1)
        assert dict(count_work(x, se)) == result['counter_work'] and dict(radius_work) == result['radius_work']
        assert dict(work) == result['source_count_work']
        assert result['source_values'] == x.size and result['off_grid_values'] == int(mask.sum())
        assert result['off_grid_fraction'] == float(mask.mean())
        assert result['old_source_radius'] == float(p['source_radius']) and result['count_source_radius'] == float(rho)
        assert result['used_source_radius'] == used and result['old_primary_admissions'] == old['primary_admissions']
        bridges, kernels = [], []
        for bridge, receiving in enumerate((old['cheap_receiving_radius'], old['old_receiving_radius'])):
            before, after = Replay(), Replay()
            before.primitive('add', receiving, p['source_radius'])
            kernels.append(after.primitive('add', receiving, used))
            base = Counter(old['bridge_work'][bridge])
            base.subtract(before.work)
            bridges.append(base + work + after.work)
        assert [dict(w) for w in bridges] == result['bridge_work']
        compare_words(np.array(kernels), a['combined_kernel_radius'])
        decisions += replay_decisions(a, p, result, old, bridges, kernels, report['budgets'])
        for key in ('prepared_primitive_operations', 'logical_sign_bits', 'logical_dither_bytes'):
            np.testing.assert_array_equal(a[key], p[key])
        replay_resources(a, result)
        error = F(*map(int, oracle['native_low_high_error_squared']))
        reference = F(*map(int, oracle['native_high_norm_squared']))
        violations = [int(np.count_nonzero(a['served_low'][..., b, :])) if error > F(tol) ** 2 * reference else 0
                      for b, tol in enumerate(report['budgets'])]
        measured.append(dict(index=result['index'], exact_source_error_squared=[[str(v.numerator), str(v.denominator)] for v in actual],
                             empirical_inaccurate_served=violations))
        words += x.size
        if result['family'] == 'sana':
            families.append((result, a))
    assert len(families) == 6
    audit_means(report, families)
    audit = dict(status='passed', finite=finite, captured_source_words=words, decisions=decisions,
        source_error_enclosures=sum(len(r['exact_source_error_squared']) for r in measured),
        all_case_work_resources_and_six_case_aggregates_replayed=True,
        report_sha256=sha256((args.directory / 'report.json').read_bytes()).hexdigest(), cases=measured,
        scope='Exact source identities and count bounds; retained parent observation/weight-norm evidence; no new native hardware, energy or whole-network guarantee')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({key: value for key, value in audit.items() if key != 'cases'}), flush=True)
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
