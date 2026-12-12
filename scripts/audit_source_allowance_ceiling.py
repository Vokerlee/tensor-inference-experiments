"""Independent monotone-ceiling replay; no new producer imports."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_low_precision_observer import arrays
from audit_native_generic_gate import Replay, compare_words, encode, parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text())
    assert report['status'] == 'complete' and len(report['cases']) == 8
    assert report['zero_source_is_a_valid_real_guard'] is False
    names = ('2026-12-12-observer-representations', '2026-12-12-observer-source-exactness')
    parents = [parent(name) for name in names]
    assert report['parents'] == {name: m['capsule_sha256'] for name, (m, _) in zip(names, parents, strict=True)}
    original, counted = [json.loads(z.read('report.json')) for _, z in parents]
    assert report['budgets'] == original['budgets'] == counted['budgets']
    decisions = words = 0
    for result, old, current in zip(report['cases'], original['cases'], counted['cases'], strict=True):
        assert result['index'] == old['index'] == current['index'] and result['family'] == old['family']
        p, actual = arrays(parents[0][1], old), arrays(parents[1][1], current)
        path = args.directory / result['statistics']
        assert sha256(path.read_bytes()).hexdigest() == result['statistics_sha256']
        with np.load(path, allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
        possible = np.zeros(actual['accepted'].shape, dtype=bool)
        radii = [Replay().primitive('add', r, 0) for r in (old['cheap_receiving_radius'], old['old_receiving_radius'])]
        words += compare_words(np.array(radii), a['zero_source_combined_radius'])
        for kind in range(2):
            for bank in range(16):
                for scope, table in enumerate(old['tables']):
                    model = Replay()
                    upper = model.norm(p['observations'][kind, bank])[1]
                    joined = model.primitive('add', upper, p['observation_radius'][kind, bank])
                    statistic = model.primitive('sqrt', model.primitive('div', model.primitive('mul', joined, joined), table['lower_sum']))
                    for bridge in range(2):
                        lhs = model.primitive('add', statistic, radii[bridge])
                        for budget, tolerance in enumerate(report['budgets']):
                            eps = F(tolerance)
                            rhs = model.primitive('mul', encode(eps / (1 + eps), False), old['low_norm_bounds'][0], up=False)
                            pos = kind, bridge, scope, budget, bank
                            possible[pos] = lhs <= rhs and rhs > 0
                            words += compare_words(np.array([lhs, rhs]), np.array([a['gate_lhs'][pos], a['gate_rhs'][pos]]))
                            assert lhs <= actual['gate_lhs'][pos]
                            compare_words(np.array(rhs), np.array(actual['gate_rhs'][pos]))
                            decisions += 1
        np.testing.assert_array_equal(possible, a['optimistic_possible'])
        assert np.all(~actual['accepted'] | possible)
        assert result['actual_primary'] == current['primary_admissions']
        assert result['optimistic_primary'] == possible[:, :, 1, 3].sum(axis=-1).tolist()
        assert result['actual_total'] == int(actual['accepted'].sum())
        assert result['optimistic_total'] == int(possible.sum())
        assert result['additional_possible'] == int(np.count_nonzero(possible & ~actual['accepted']))
    audit = dict(status='passed', decisions=decisions, compared_scalar_words=words,
        all_actual_admissions_contained=True, all_zero_source_lhs_no_larger=True,
        report_sha256=sha256((args.directory / 'report.json').read_bytes()).hexdigest(),
        scope='Optimistic ceiling only; real source error has not been removed and the oracle is not deployable')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)
    for _, archive in parents:
        archive.close()


if __name__ == '__main__':
    main()
