"""Stronger deterministic control on the complete unchanged finite domain."""

import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

from covariance_bias_correction import cases, evaluate
from experiment_evidence import save_report, source_provenance
from probe_covariance_bias_correction import serializable
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENT = '2026-12-12-covariance-bias-correction'


def signature(record):
    return (record['domain'], tuple(map(F, record['source'])), tuple(record['u']), tuple(record['v']),
            tuple(tuple(g) for g in record['groups']))


def paired_summary(bucket, current, previous):
    raw = current['mse']['uncorrected']
    corrected = current['mse']['full_guard']
    stochastic = F(previous['mse']['full_guard'])
    oracle = F(previous['mse']['exact_bias_oracle'])
    assert raw == F(previous['mse']['rne'])
    bucket['cases'] += 1
    bucket['zero_reference'] += current['reference'] == 0
    bucket['rne_strict_gain'] += corrected < raw
    bucket['nonzero_rne_shift'] += current['full_shift'] != 0
    bucket['corrected_rne_beats_sr'] += corrected < stochastic
    bucket['corrected_sr_beats_rne'] += stochastic < corrected
    bucket['corrected_methods_tie'] += stochastic == corrected
    bucket['zero_error_nonzero_reference'] += corrected == 0 and current['reference'] != 0
    bucket['mse_rne_raw_sum'] += raw
    bucket['mse_rne_corrected_sum'] += corrected
    bucket['mse_sr_corrected_sum'] += stochastic
    bucket['mse_sr_oracle_sum'] += oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    provenance = source_provenance(ROOT, (Path(__file__).name, 'covariance_bias_correction.py',
        'probe_covariance_bias_correction.py', 'probe_norm_probe_sampling.py', 'experiment_evidence.py'))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest, archive = capsule(PARENT)
    previous_report = json.loads(archive.read('report.json'))
    assert previous_report['status'] == 'complete'
    assert sha256(archive.read(previous_report['statistics'])).hexdigest() == previous_report['statistics_sha256']
    report = dict(status='running', scope=__doc__, **provenance,
        parents={PARENT: manifest['capsule_sha256']}, domains=previous_report['domains'], records=0,
        parameters=dict(step=1, rounding='Exact nearest-even integer codes, a degenerate law with no random draw'),
        work_scope='Covariance term is identically zero: proposed4HG prepared U/V coefficients and8 G-term reductions per output, plus scalar products/radii/shrink. Native omission, ports, finite coefficient and epilogue arithmetic remain unvalidated.',
        all_sources_receivers_groupings_and_references_unchanged=True,
        scope_limit='Exact pointwise local error contract only; no neural downstream dominance, physical energy or novelty claim')
    save_report(args.output / 'report.json', report)
    buckets = {}
    output = args.output / 'cases.jsonl.gz'
    with archive.open(previous_report['statistics']) as parent_stream, gzip.GzipFile(fileobj=parent_stream) as parent_gzip, \
            io.TextIOWrapper(parent_gzip, encoding='utf-8') as parent_text, output.open('wb') as output_stream, \
            gzip.GzipFile(filename='', mode='wb', fileobj=output_stream, mtime=0) as compressed:
        for index, (old, spec) in enumerate(zip(map(json.loads, parent_text), cases(), strict=True)):
            domain, source, u, v, groups = spec
            assert old['index'] == index and signature(old) == (domain, source, u, v, groups)
            current = dict(index=index, domain=domain, rounding='rne', **evaluate(source, u, v, groups, rounding='rne'))
            paired_summary(buckets.setdefault(domain + ':groups' + str(len(groups)), Counter()), current, old)
            compressed.write((json.dumps(serializable(current), separators=(',', ':')) + '\n').encode())
            report['records'] = index + 1
    assert report['records'] == 11913
    report.update(status='complete', statistics=output.name, statistics_sha256=sha256(output.read_bytes()).hexdigest(),
                  summary=serializable(buckets))
    save_report(args.output / 'report.json', report)
    print(json.dumps(report['summary']), flush=True)
    archive.close()


if __name__ == '__main__':
    main()
