"""Independently replay the saved-spectrum rank screen with aligned integers."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity
from experiment_evidence import save_report
from probe_norm_probe_sampling import capsule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report_raw = (args.directory / 'report.json').read_bytes()
    report = json.loads(report_raw)
    assert report['status'] == 'complete'
    manifest, archive = capsule('2026-12-11-full-operator-geometry')
    parent_raw = archive.read('report.json')
    parent = json.loads(parent_raw)
    assert manifest['capsule_sha256'] == report['parent_capsule_sha256']
    assert sha256(parent_raw).hexdigest() == report['parent_report_sha256']
    assert parent['experiments']['commit'] == report['parent_source']
    assert json.loads(archive.read('audit.json'))['status'] == 'passed'
    assert len(parent['cases']) == len(report['cases']) == 8
    checked = possible = 0
    for old, current in zip(parent['cases'], report['cases'], strict=True):
        assert all(current[k] == old[k] for k in ('index','family','role','weight_key'))
        assert set(current['variants']) == {'checkpoint','pot_w8'}
        raw = archive.read(old['statistics'])
        assert sha256(raw).hexdigest() == old['statistics_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            for name, saved in current['variants'].items():
                values = arrays[name+'_linear']
                assert saved['shape'] == old['variants'][name]['shape']
                assert len(values) == min(saved['shape']) == saved['eigenvalues']
                assert np.isfinite(values).all() and (values >= 0).all()
                assert saved['spectrum_identity'] == array_identity(values)
                pairs = [float(v).as_integer_ratio() for v in values]
                denominator = max(d for _,d in pairs)
                integers = sorted((n*(denominator//d) for n,d in pairs), reverse=True)
                total, largest = sum(integers), integers[0]
                tail = total-sum(integers[:2])
                minimum = None
                if largest:
                    prefix = [0]
                    for v in integers:
                        prefix.append(prefix[-1]+v)
                    minimum = next(i for i,s in enumerate(prefix) if total-s < largest)
                expected = dict(trace=str(F(total,denominator)), lambda_max=str(F(largest,denominator)),
                    stable_rank=str(F(total,largest)) if largest else None,
                    rank2_tail=str(F(tail,denominator)),
                    rank2_tail_to_spectral=str(F(tail,largest)) if largest else None,
                    rank2_strict_improvement_possible=tail < largest,
                    minimum_rank_for_strict_trace_improvement=minimum,
                    stable_rank_decimal=float(F(total,largest)) if largest else None,
                    rank2_tail_to_spectral_decimal=float(F(tail,largest)) if largest else None)
                assert all(saved[k] == v for k,v in expected.items())
                checked += 1
                possible += tail < largest
    assert checked == report['spectra_checked'] == 16
    assert possible == report['rank2_opportunity_count']
    save_report(args.directory/'audit.json', dict(status='passed', spectra_checked=checked,
        rank2_opportunity_count=possible, all_summaries_independently_replayed=True,
        report_sha256=sha256(report_raw).hexdigest(),
        auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Exact arithmetic on saved numerical spectra, not actual-operator enclosures or native/task/energy validation'))
    archive.close()
    print(f'Independent aligned-integer replay passed for {checked} spectra; rank-two opportunities {possible}')


if __name__ == '__main__':
    main()
