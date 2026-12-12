"""Independent deterministic output and paired finite-domain replay."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

from audit_covariance_bias_correction import audit_case, domain_keys
from audit_native_generic_gate import parent


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report_path = args.directory / 'report.json'
    report = json.loads(report_path.read_text())
    assert report['status'] == 'complete' and report['records'] == 11913
    assert report['parameters']['step'] == 1
    assert report['experiments']['commit'] == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    for name, digest in report['source_sha256'].items():
        assert Path(name).name == name and sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest() == digest
    manifest, archive = parent('2026-12-12-covariance-bias-correction')
    assert report['parents'] == {'2026-12-12-covariance-bias-correction': manifest['capsule_sha256']}
    old_report = json.loads(archive.read('report.json'))
    assert report['domains'] == old_report['domains'] and json.loads(archive.read('audit.json'))['status'] == 'passed'
    current_path = args.directory / report['statistics']
    assert sha256(current_path.read_bytes()).hexdigest() == report['statistics_sha256']
    expected, domains, buckets = domain_keys(), Counter(), {}
    count = 0
    with archive.open(old_report['statistics']) as old_stream, gzip.GzipFile(fileobj=old_stream) as old_gzip, \
            io.TextIOWrapper(old_gzip, encoding='utf-8') as old_text, gzip.open(current_path, 'rt') as current_text:
        for index, (old, current) in enumerate(zip(map(json.loads, old_text), map(json.loads, current_text), strict=True)):
            assert current['index'] == old['index'] == index and current['rounding'] == 'rne'
            for name in ('domain', 'source', 'u', 'v', 'groups'):
                assert current[name] == old[name]
            key, errors, reference, _, shift, outcomes = audit_case(current)
            assert outcomes == 1 and key in expected and all(F(v) == 0 for v in current['variance'])
            expected.remove(key)
            assert errors['uncorrected'] == errors['rne'] == F(old['mse']['rne'])
            assert errors['full_guard'] <= errors['uncorrected'] - shift ** 2
            domains[current['domain']] += 1
            bucket = buckets.setdefault(key[0] + ':groups' + str(len(key[4])), Counter())
            raw, corrected = errors['uncorrected'], errors['full_guard']
            sr, oracle = F(old['mse']['full_guard']), F(old['mse']['exact_bias_oracle'])
            bucket['cases'] += 1
            bucket['zero_reference'] += reference == 0
            bucket['rne_strict_gain'] += corrected < raw
            bucket['nonzero_rne_shift'] += shift != 0
            bucket['corrected_rne_beats_sr'] += corrected < sr
            bucket['corrected_sr_beats_rne'] += sr < corrected
            bucket['corrected_methods_tie'] += sr == corrected
            bucket['zero_error_nonzero_reference'] += corrected == 0 and reference != 0
            for name, value in (('rne_raw', raw), ('rne_corrected', corrected), ('sr_corrected', sr), ('sr_oracle', oracle)):
                bucket['mse_' + name + '_sum'] += value
            count += 1
    assert count == 11913 and not expected and dict(domains) == report['domains']
    for key, values in buckets.items():
        assert set(values) == set(report['summary'][key])
        assert all(F(report['summary'][key][name]) == value for name, value in values.items())
    audit = dict(status='passed', deterministic_cases=count, independent_outcomes=count,
        every_pointwise_gain_and_complete_paired_summary_checked=True,
        stochastic_parent_immutable=True, report_sha256=sha256(report_path.read_bytes()).hexdigest(),
        scope='Exact local pointwise error only; no finite epilogue, downstream neural quality, energy or novelty validation')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)
    archive.close()


if __name__ == '__main__':
    main()
