"""Independent exact replay of optional-RNE bounds from immutable scalar evidence.

No new weights or receiving products and no imports from the new producer/core.
The parent proof is checked by identity and audit receipt, not rerun here.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

import numpy as np

from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]


def independent_summary(floors, low, high):
    l, d, u = sum(floors, F()), sum(low, F()), sum(high, F())
    reduction = sum((max(F(), a - b) for a, b in zip(low, floors, strict=True)), F())
    hybrid_floor = d - reduction
    absolute_cap = sum((max(F(), a - b) for a, b in zip(high, floors, strict=True)), F())
    if u:
        caps = [F(1), (u - hybrid_floor) / u]
        if d:
            caps.append(absolute_cap / d)
        hybrid_cap, mandatory_cap = min(caps), max(F(), (u - l) / u)
    else:
        hybrid_cap = mandatory_cap = F()
    return dict(rows=len(floors), mandatory_pair_floor=str(l), rne_lower=str(d), rne_upper=str(u),
        mandatory_pair_aggregate_excluded=l > u, mandatory_pair_relative_gain_cap=str(mandatory_cap),
        hybrid_error_floor=str(hybrid_floor), hybrid_absolute_gain_cap=str(absolute_cap),
        hybrid_relative_gain_cap=str(hybrid_cap), hybrid_relative_gain_cap_decimal=float(hybrid_cap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw_report = (args.output / 'report.json').read_bytes()
    report = json.loads(raw_report)
    assert report['status'] == 'complete' and report['bits'] == [4, 6, 8]
    assert report['caps_are_not_achievable_gains'] and not report['network_task_energy_or_novel_algorithm_validated']
    assert not report['new_weights_sources_randomness_or_receiving_products']
    assert report['experiments'] == dict(commit=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), dirty=False)
    for name, value in report['source_sha256'].items():
        assert sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == value
    manifest, archive = capsule('2026-12-12-pairing-class-floor')
    raw_parent = archive.read('report.json')
    parent, audit = json.loads(raw_parent), json.loads(archive.read('audit.json'))
    assert report['parent_capsule_sha256'] == manifest['capsule_sha256']
    assert report['parent_report_sha256'] == audit['report_sha256'] == sha256(raw_parent).hexdigest()
    assert audit['status'] == 'passed' and parent['status'] == 'complete'
    assert report['parent_source'] == parent['experiments']['commit']
    epsilon = F(parent['upper_model']['epsilon'])
    assert epsilon == F(report['epsilon']) == F(1, 2**20)
    assert len(report['cases']) == len(parent['cases']) == 8
    families, row_bits = {}, 0
    for record, old in zip(report['cases'], parent['cases'], strict=True):
        assert [record[k] for k in ('index', 'family', 'shape')] == [old[k] for k in ('index', 'family', 'shape')]
        raw = archive.read(old['statistics'])
        assert sha256(raw).hexdigest() == old['statistics_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            saved = {k: arrays[k] for k in ('lower', 'upper', 'observed_squared', 'rounding_radius_squared')}
        raw = (args.output / record['statistics']).read_bytes()
        assert sha256(raw).hexdigest() == record['statistics_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            actual = {k: arrays[k] for k in arrays.files}
        collections = families.setdefault(old['family'], [[[], [], []] for _ in range(3)])
        for b in range(3):
            floors, low, high = [], [], []
            for row in range(old['shape'][0]):
                floor, upper = F(str(saved['lower'][b, row])), F(str(saved['upper'][b, row]))
                a, r = F(str(saved['observed_squared'][b, row])), F(str(saved['rounding_radius_squared'][b, row]))
                assert a >= 0 and r >= 0 and floor >= 0
                assert upper == (1 + epsilon) * a + (1 + 1 / epsilon) * r
                lower = max(F(), (1 - epsilon) * (a - r / epsilon))
                assert lower <= upper
                assert F(str(actual['rne_lower'][b, row])) == lower
                assert F(str(actual['hybrid_error_lower'][b, row])) == lower - max(F(), lower - floor)
                assert F(str(actual['absolute_gain_upper'][b, row])) == max(F(), upper - floor)
                one = independent_summary([floor], [lower], [upper])
                assert F(str(actual['relative_gain_upper'][b, row])) == F(one['hybrid_relative_gain_cap'])
                floors.append(floor)
                low.append(lower)
                high.append(upper)
                row_bits += 1
            assert record['bounds_by_bit'][b] == independent_summary(floors, low, high)
            for collection, values in zip(collections[b], (floors, low, high), strict=True):
                collection.extend(values)
        print(json.dumps(dict(index=old['index'], scalar_envelopes_replayed=3 * old['shape'][0])), flush=True)
    expected = {name: [independent_summary(*collection) for collection in columns]
                for name, columns in families.items()}
    assert report['families'] == expected
    assert report['row_bit_cases'] == row_bits == parent['row_bit_cases']
    result = dict(status='passed', row_bit_cases=row_bits, cases=8,
        parent_certificates_reused_without_reexecution=True,
        all_reference_lower_intervals_per_row_caps_and_aggregate_fields_checked=True,
        report_sha256=sha256(raw_report).hexdigest(), auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Exact opportunity ceilings for optional RNE before coins, not achievable gains, final task quality or energy')
    (args.output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    archive.close()


if __name__ == '__main__':
    main()
