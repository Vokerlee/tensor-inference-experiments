"""Independent finite-tree, confidence, eligibility and conditional-work replay."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from audit_low_precision_observer import arrays
from audit_native_generic_gate import Replay, compare_words, encode, fraction, parent


def vertex_dp(lifetime, groups, budget):
    if not budget:
        return 0
    counts = [1] + [0] * (budget - 1)
    answer = 0
    for _ in range(lifetime):
        answer += groups * sum(counts)
        counts = [sum(counts[k - j] * math.comb(groups, j) for j in range(min(k, groups) + 1))
                  for k in range(budget)]
    return answer


def audit_finite(record):
    expected_domains = {(l, g, b) for l in range(1, 5) for g in range(1, 4) for b in range(l * g + 1)}
    assert {(r['lifetime'], r['groups'], r['budget']) for r in record['tree']} == expected_domains
    for r in record['tree']:
        l, g, b = r['lifetime'], r['groups'], r['budget']
        targets = {(t, i, history) for t in range(l) for i in range(g)
                   for history in product((0, 1), repeat=g * t) if sum(history) < b}
        assert r['vertices'] == len(targets) == vertex_dp(l, g, b)
    for key, records in record['traces'].items():
        budget = int(key)
        assert [r['seed'] for r in records] == list(range(8))
        for r in records:
            rejected = queries = forced = wrong = 0
            modes, prefix = [], ''
            bits = format(r['seed'], '03b')
            for step in range(4):
                if rejected >= budget:
                    modes.append('forced_HIGH')
                    forced += 1
                    continue
                queries += 1
                label = int(bits[step]) if step < 3 else int(int(prefix, 2) != r['seed'])
                wrong += int(step == 3 and label == 0)
                prefix += str(label)
                rejected += label
                modes.append('HIGH' if label else 'LOW')
            assert r == dict(seed=r['seed'], modes=modes, queries=queries, forced_high=forced,
                             high=sum(m != 'LOW' for m in modes), low=modes.count('LOW'), inaccurate_low=wrong)
        failure = F(sum(r['inaccurate_low'] for r in records), 8)
        assert failure <= min(F(1), F(vertex_dp(4, 1, budget), 8))
    assert sum(r['inaccurate_low'] for r in record['traces']['4']) == 8
    assert F(8, 8) > F(4, 8)  # Incorrect fixed-input-to-conditional reuse mutation.
    for r in record['hidden_seed_mutation']:
        assert r == dict(seed=r['seed'], modes=['LOW', 'LOW'], queries=2, forced_high=0, high=0, low=2, inaccurate_low=1)
    assert len(record['hidden_seed_mutation']) == 8
    # Independently enumerate fixed final targets: each fails on exactly one seed.
    assert all(sum(seed == target for seed in range(8)) == 1 for target in range(8))
    assert record['fixed_state_failure_numerator'] == dict(root=0, informative_depth1=0,
        informative_depth2=0, each_of_eight_final_targets=1) and record['denominator'] == 8
    return len(expected_domains)


def audit_table(table, denominator):
    count, resolution = 63, 256
    width = count * resolution
    assert table['count'] == count and table['resolution'] == resolution
    assert table['risk_denominator'] == denominator

    def passes(j):
        return width ** j * (2 * width) ** (width - j) * denominator ** resolution <= (3 * j) ** j * (3 * (width - j)) ** (width - j)

    j = table['j']
    assert 0 <= j <= width // 3
    assert fraction(table['lower_sum']) == F(3 * j, resolution)
    assert table['enabled'] == (j > 0)
    if j:
        assert passes(j)
        assert j == width // 3 or not passes(j + 1)
    elif passes(0):
        assert not passes(1)


def audit_resources(a, result, configs):
    m, k, n = result['shape']
    h, j, p = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
    g, base = result['groups'], m * h * p
    bh, bl = 2 * h * 128 * p * 128, 2 * j * 256 * p * 128
    for direction in range(2):
        setup = (63 * p * h if direction == 0 else k * p) / (g * base)
        setup_bytes = (bh if direction == 0 else 2 * p * 128 * 128) / g
        for form in range(3):
            low = j / h + (1 / p if form == 0 else j / (h * p))
            bank = 2 * h * 128 * 128 if form == 0 else 2 * j * 256 * 128
            for ci, (lifetime, _) in enumerate(configs):
                for policy in range(2):
                    descriptor = result['descriptors'][ci]
                    amort = lifetime if policy else 1
                    prep = setup / amort
                    on = descriptor['valid'] and descriptor['tables'][policy]['enabled'] and low + prep < 1
                    pos = direction, form, ci, policy
                    assert bool(a['configured'][pos]) == on
                    accepted = a['accepted'][form, ci, policy]
                    issue = low + prep + ~accepted if on else np.ones(accepted.shape)
                    np.testing.assert_array_equal(issue, a['conditional_issue'][pos])
                    np.testing.assert_array_equal(issue * base * 256, a['conditional_lhs_bytes'][pos])
                    np.testing.assert_array_equal(issue * base * 512, a['conditional_fp32_return_bytes'][pos])
                    lower = (np.where(accepted, bl - bh, bl) + bank) / g
                    upper = np.full(accepted.shape, (bl + bank) / g) if g > 1 else lower
                    extra = np.stack((lower, upper), axis=-1) + setup_bytes / amort if on else np.zeros(accepted.shape + (2,))
                    np.testing.assert_array_equal(extra, a['conditional_rhs_program_extra'][pos])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text())
    assert report['status'] == 'complete' and len(report['cases']) == 8
    configs = [(l, b) for l in (1, 2, 4, 8, 20) for b in (1, 2, 4)]
    assert report['configurations'] == [list(x) for x in configs]
    assert report['forms'] == ['bf16_full_norm', 'exact_int8_cheap', 'exact_int8_full_norm']
    finite_domains = audit_finite(report['finite'])
    names = ('2026-12-11-exact-residual-observation', '2026-12-12-native-generic-gate',
             '2026-12-12-observer-representations', '2026-12-12-observer-source-exactness')
    parents = [parent(name) for name in names]
    assert report['parents'] == {name: m['capsule_sha256'] for name, (m, _) in zip(names, parents, strict=True)}
    direct, native, representation, counted = [json.loads(z.read('report.json')) for _, z in parents]
    assert report['budgets'] == native['budgets'] == counted['budgets']
    decisions = scalar_words = 0
    families, checked_tables = [], set()
    for result, d, n, r, c in zip(report['cases'], direct['cases'], native['cases'], representation['cases'], counted['cases'], strict=True):
        assert result['index'] == d['index'] == n['index'] == r['index'] == c['index']
        assert result['shape'] == n['shape'] and result['full_rows'] == n['full_rows'] and result['family'] == n['network']
        g = (n['full_rows'] or n['shape'][0]) // n['shape'][0]
        assert result['groups'] == g
        da, na, ra, ca = [arrays(parent[1], record) for parent, record in zip(parents, (d, n, r, c), strict=True)]
        path = args.directory / result['statistics']
        assert sha256(path.read_bytes()).hexdigest() == result['statistics_sha256']
        with np.load(path, allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
        assert a['accepted'].shape == (3, 15, 2, 4, 16)
        for ci, (lifetime, budget) in enumerate(configs):
            desc = result['descriptors'][ci]
            valid = budget <= g * lifetime
            assert desc['valid'] == valid
            if not valid:
                assert desc == dict(valid=False, vertices=0, binary_vertices=0, tables=[])
                continue
            v = vertex_dp(lifetime, g, budget)
            assert desc['vertices'] == v and v >= g * lifetime
            binary = sum(math.comb(g * lifetime, b) for b in range(1, budget + 1))
            assert desc['binary_vertices'] == binary and v <= binary
            for policy, denominator in enumerate((100 * g * lifetime, 100 * v)):
                table = desc['tables'][policy]
                if denominator not in checked_tables:
                    audit_table(table, denominator)
                    checked_tables.add(denominator)
                else:
                    audit_table(table, denominator)
        observations = [da['direct_error_observations'][0], ra['observations'][0], ra['observations'][0]]
        radii = [na['observation_radius'], ra['observation_radius'][0], ra['observation_radius'][0]]
        kernels = [na['kernel_radius'], ca['combined_kernel_radius'][0], ca['combined_kernel_radius'][1]]
        for form in range(3):
            for bank in range(16):
                upper = Replay().norm(observations[form][bank])[1]
                for ci, desc in enumerate(result['descriptors']):
                    for policy in range(2):
                        for budget, tolerance in enumerate(report['budgets']):
                            pos = form, ci, policy, budget, bank
                            lhs, rhs, accepted = np.float32(math.inf), np.float32(0), False
                            if desc['valid'] and desc['tables'][policy]['enabled']:
                                table, model = desc['tables'][policy], Replay()
                                added = model.primitive('add', upper, radii[form][bank])
                                statistical = model.primitive('sqrt', model.primitive('div', model.primitive('mul', added, added), table['lower_sum']))
                                lhs = model.primitive('add', statistical, kernels[form])
                                eps = F(tolerance)
                                rhs = model.primitive('mul', encode(eps / (1 + eps), False), na['low_norm_bounds'][0], up=False)
                                accepted = bool(lhs <= rhs and rhs > 0)
                            assert accepted == bool(a['accepted'][pos])
                            scalar_words += compare_words(np.array([lhs, rhs]), np.array([a['gate_lhs'][pos], a['gate_rhs'][pos]]))
                            decisions += 1
        assert np.all(~a['accepted'][:, :, 1] | a['accepted'][:, :, 0])
        assert result['primary_admissions'] == a['accepted'][:, :, :, 3].sum(axis=-1).tolist()
        audit_resources(a, result, configs)
        if result['family'] == 'sana':
            families.append(a)
    for key, values in report['conditional_saved_sana_means'].items():
        axis = -2 if key.endswith('extra') else -1
        np.testing.assert_array_equal(np.stack([a[key] for a in families]).mean(axis=(0, axis)), np.array(values))
    audit = dict(status='passed', finite_tree_domains=finite_domains, decisions=decisions,
        compared_scalar_words=scalar_words, confidence_descriptors=len(checked_tables),
        forced_tail_and_hidden_state_mutations_checked=True, conditional_resources_and_aggregates_replayed=True,
        report_sha256=sha256((args.directory / 'report.json').read_bytes()).hexdigest(),
        scope='Finite premises and saved-group conditional opportunity only, not a measured feedback trajectory, policy cost or energy')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
