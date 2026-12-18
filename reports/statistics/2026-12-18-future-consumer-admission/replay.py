"""Recompute retention comparisons from frozen service records."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    'grn': ('2026-12-18-grn-retention-service', '71ae091465461a78a1b0bc29eef01b7e2da2c972da51775370d36c3c4fd184aa'),
    'wan': ('2026-12-17-wan-cache-publication', 'b82f5ab4341ea3dbe2ba3040256494153696399c0438a07453b8faeaf63a7d99'),
    'ltx': ('2026-12-17-ltx-fanout-exact', '4ef45b63754bc184985a8b52b3e9d7449d5020c2d14ab217c3840d63def1e2eb'),
}
BASE = ('raw', 'reuse')


def read(parent):
    folder, digest = PARENTS[parent]
    payload = (ROOT / folder / 'evidence.zip').read_bytes()
    assert sha256(payload).hexdigest() == digest
    with ZipFile(io.BytesIO(payload)) as archive:
        return json.loads(gzip.decompress(archive.read('report.json.gz')))


def feasible(row):
    return row['finish'] is not None and row['peak_live'] <= row['cap']


def ranking(row):
    return (not feasible(row), row['finish'] if feasible(row) else 0)


def robust_choice(block, profile):
    peers = [part for key, part in profile.items() if key != block]
    assert len(peers) == 2

    def dominates(routes, path):
        return ranking(routes[path]) <= ranking(routes[BASE])

    improved = [path for path in profile[block] if path != BASE
                and all(feasible(routes[path]) and dominates(routes, path) for routes in peers)
                and any(ranking(routes[path]) < ranking(routes[BASE]) for routes in peers)]
    if not improved:
        return BASE
    return min(improved, key=lambda path: (max(routes[path]['finish'] for routes in peers), path))


def grn(records):
    profiles = defaultdict(lambda: defaultdict(dict))
    for row in records:
        key = tuple(row[name] for name in ('cap', 'gap', 'issue', 'lanes', 'roots'))
        profiles[key][row['block']][row['route'], row['replace']] = row
    summaries = defaultdict(Counter)
    details = []
    static_by_cap = defaultdict(lambda: defaultdict(Counter))
    for key, profile in sorted(profiles.items()):
        for block, routes in sorted(profile.items()):
            assert len(routes) == 9
            oracle = min(routes, key=lambda path: (ranking(routes[path]), path != BASE, path))
            selected = robust_choice(block, profile)
            base = routes[BASE]
            for path, row in routes.items():
                stat = static_by_cap[key[0]]['/'.join(path)]
                stat['feasible'] += feasible(row)
                stat['ticks'] += row['finish'] if feasible(row) else 0
            summary = summaries[key[0]]
            for name, path in [('fixed', BASE), ('held_block', selected), ('oracle', oracle)]:
                row = routes[path]
                summary[name + '_feasible'] += feasible(row)
                summary[name + '_wins'] += ranking(row) < ranking(base)
                summary[name + '_regressions'] += ranking(row) > ranking(base)
                if feasible(row) and feasible(base):
                    summary[name + '_net_ticks_saved_on_common'] += base['finish'] - row['finish']
            summary['cases'] += 1
            if selected != BASE:
                summary['switched'] += 1
                chosen = routes[selected]
                if feasible(base) and feasible(chosen):
                    saving = base['finish'] - chosen['finish']
                    summary['largest_switch_saving'] = max(summary.get('largest_switch_saving', saving), saving)
                    summary['smallest_switch_saving'] = min(summary.get('smallest_switch_saving', saving), saving)
            summary['oracle_only_pool_feasible'] += any(
                row['finish'] is not None and row['peak_live'] > row['cap'] for row in routes.values()
            ) and not feasible(routes[oracle])
            details.append(dict(profile=key, block=block,
                                fixed=base, selected=routes[selected], oracle=routes[oracle]))
    best_static = {cap: min(stats.items(), key=lambda entry: (-entry[1]['feasible'], entry[1]['ticks'],
                                                               entry[0] != '/'.join(BASE), entry[0]))
                   for cap, stats in static_by_cap.items()}
    return dict(by_capacity=dict(summaries), best_static=best_static, selected=details)


def wan(records):
    result = {}
    for key, record in records.items():
        rows = record['timeline']
        a, b, d = (list(row['packed_after'][mode] + row['other_raw'] for row in rows)
                   for mode in ('full', 'pruned', 'lazy'))
        assert len(a) == 84 and all(b_i <= min(a_i, d_i) for a_i, b_i, d_i in zip(a, b, d, strict=True))
        for mode, series in [('full', a), ('pruned', b), ('lazy', d)]:
            assert max(series) == record['published'][f'peak_{mode}_packed_and_raw']
        result[key] = dict(peak_full=max(a), peak_early=max(b), peak_deferred=max(d),
                           peak_drop=max(a) - max(b), calls_smaller=sum(x > y for x, y in zip(a,b,strict=True)),
                           remaining_excess_64_mib=max(0, max(b) - 64 * 2**20),
                           extra_lazy_peak=max(d) - max(b),
                           reclaimed_publication=record['published']['full_publication_bytes'] -
                           record['published']['live_publication_bytes'])
    assert result['bear/4'] == result['vtest/4'] and result['bear/6'] == result['vtest/6']
    return result


def ltx(summaries):
    result = {}
    for key, routes in sorted(summaries.items()):
        if key.split('/')[1:] != ['INT8', '64']:
            continue
        row = {d: routes[f'2048/32/1/{d}/wide/demand']
               for d in ('all', 'known-one', 'late-one')}
        assert row['known-one']['exact_output_bytes'] == row['late-one']['exact_output_bytes']
        assert row['known-one']['late_peak'] <= row['late-one']['late_peak'] <= row['all']['late_peak']
        result[key] = row
    assert len(result) == 2
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = dict(grn=grn(read('grn')['records']), wan=wan(read('wan')['records']),
                  ltx=ltx(read('ltx')['summaries']))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True))
    for key, data in [('grn', result['grn']['by_capacity']), ('static', result['grn']['best_static']), ('wan', result['wan']),
                      ('ltx', {k: {d: (r['late_peak'], r['exact_output_bytes']) for d, r in v.items()}
                               for k, v in result['ltx'].items()})]:
        print(key, json.dumps(data, sort_keys=True))


if __name__ == '__main__':
    main()
