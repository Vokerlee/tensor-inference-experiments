"""Read exact saved pair-class bounds with optional deterministic RNE actions.

No weights, source inference, random draws or receiving products. Resulting
caps concern the saved sum of local squared errors, not network task quality.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from experiment_evidence import source_provenance, save_report
from pairing_hybrid_envelope import EPSILON, envelope, reference_lower
from probe_norm_probe_sampling import capsule


ROOT = Path(__file__).resolve().parents[1]
PARENT = '2026-12-12-pairing-class-floor'
BITS = (4, 6, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'pairing_hybrid_envelope.py', 'probe_norm_probe_sampling.py',
        'experiment_evidence.py', 'array_evidence_audit.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest, archive = capsule(PARENT)
    parent_bytes = archive.read('report.json')
    parent = json.loads(parent_bytes)
    parent_audit = json.loads(archive.read('audit.json'))
    assert parent_audit['status'] == 'passed' and parent_audit['report_sha256'] == sha256(parent_bytes).hexdigest()
    assert parent['status'] == 'complete' and parent['bits'] == list(BITS)
    assert F(parent['upper_model']['epsilon']) == EPSILON
    report = dict(status='running', scope=__doc__, **provenance, bits=BITS, cases=[],
        parent_capsule_sha256=manifest['capsule_sha256'], parent_report_sha256=sha256(parent_bytes).hexdigest(),
        parent_source=parent['experiments']['commit'], epsilon=str(EPSILON),
        action_contract='Free input-aware RNE or arbitrary packet-local pair matching, selected before independent pair coins; compare within each fixed bit width',
        caps_are_not_achievable_gains=True, network_task_energy_or_novel_algorithm_validated=False,
        new_weights_sources_randomness_or_receiving_products=False,
        aggregation='Unchanged finite row sums within each family and bit; no raw-MSE pooling across unrelated models')
    save_report(args.output / 'report.json', report)
    families, row_bits = {}, 0
    for old in parent['cases']:
        raw = archive.read(old['statistics'])
        assert sha256(raw).hexdigest() == old['statistics_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            saved = {k: arrays[k] for k in ('lower', 'upper', 'observed_squared', 'rounding_radius_squared')}
        summary, reference_rows, hybrid_rows, gain_rows, relative_rows = [], [], [], [], []
        collections = families.setdefault(old['family'], [[[], [], []] for _ in BITS])
        for b, bits in enumerate(BITS):
            lower = [F(str(v)) for v in saved['lower'][b]]
            upper = [F(str(v)) for v in saved['upper'][b]]
            reference = [reference_lower(F(str(a)), F(str(r))) for a, r in zip(
                saved['observed_squared'][b], saved['rounding_radius_squared'][b], strict=True)]
            hybrid = [min(l, d) for l, d in zip(lower, reference, strict=True)]
            gains = [max(F(), u - l) for l, u in zip(lower, upper, strict=True)]
            relative = [F(envelope([l], [d], [u])['hybrid_relative_gain_cap'])
                        for l, d, u in zip(lower, reference, upper, strict=True)]
            summary.append(envelope(lower, reference, upper))
            reference_rows.append(list(map(str, reference)))
            hybrid_rows.append(list(map(str, hybrid)))
            gain_rows.append(list(map(str, gains)))
            relative_rows.append(list(map(str, relative)))
            for collection, values in zip(collections[b], (lower, reference, upper), strict=True):
                collection.extend(values)
            row_bits += len(lower)
        filename = f"case{old['index']:02d}.npz"
        np.savez_compressed(args.output / filename, rne_lower=np.array(reference_rows),
            hybrid_error_lower=np.array(hybrid_rows), absolute_gain_upper=np.array(gain_rows),
            relative_gain_upper=np.array(relative_rows))
        record = dict(index=old['index'], family=old['family'], shape=old['shape'],
            bounds_by_bit=summary, statistics=filename,
            statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest())
        report['cases'].append(record)
        save_report(args.output / 'report.json', report)
        print(json.dumps(dict(index=old['index'], hybrid_caps=[s['hybrid_relative_gain_cap_decimal'] for s in summary])), flush=True)
    report['families'] = {name: [envelope(*collection) for collection in columns]
                          for name, columns in families.items()}
    report['row_bit_cases'] = row_bits
    assert row_bits == parent['row_bit_cases']
    report['status'] = 'complete'
    save_report(args.output / 'report.json', report)
    archive.close()


if __name__ == '__main__':
    main()
