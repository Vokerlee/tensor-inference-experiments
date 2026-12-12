"""Read an optimistic projection-information budget from OLD complete spectra.

No activations, weights, receiving products or new eigensolver are needed.
Arithmetic is exact on the SAVED numerical eigenvalues; these are not enclosed
eigenvalues of the actual operators. This screens a trace-based certificate,
not the accuracy of least-squares quantization or all possible observers.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity
from experiment_evidence import source_provenance, save_report
from probe_norm_probe_sampling import capsule
from projection_rank_budget import spectral_rank_budget


ROOT = Path(__file__).resolve().parents[1]
PARENT = '2026-12-11-full-operator-geometry'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'projection_rank_budget.py', 'probe_norm_probe_sampling.py',
        'array_evidence_audit.py', 'experiment_evidence.py'))
    manifest, archive = capsule(PARENT)
    parent_raw = archive.read('report.json')
    parent, audit = json.loads(parent_raw), json.loads(archive.read('audit.json'))
    assert parent['status'] == 'complete' and audit['status'] == 'passed'
    assert audit['report_sha256'] == sha256(parent_raw).hexdigest()
    report = dict(status='running', scope=__doc__, **provenance, cases=[],
        parent_capsule_sha256=manifest['capsule_sha256'],
        parent_report_sha256=sha256(parent_raw).hexdigest(),
        parent_source=parent['experiments']['commit'],
        spectrum_contract='Exact rational readout of stored FP64 linear spectra; NOT actual-operator spectral certification',
        rank2_contract='Any rank-at-most-two orthogonal reconstruction subspace, even chosen freely from current data; remaining error bounded through its Frobenius norm',
        control='Same residual norm times the prepared numerical largest singular value',
        current_rne_pairing_population=False, final_task_energy_or_new_algorithm_validated=False,
        new_weights_sources_products_randomness_or_eigensolver=False)
    save_report(args.output / 'report.json', report)
    checked = 0
    for old in parent['cases']:
        raw = archive.read(old['statistics'])
        assert sha256(raw).hexdigest() == old['statistics_sha256']
        record = dict(index=old['index'], family=old['family'], role=old['role'],
                      weight_key=old['weight_key'], variants={})
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            for name in ('checkpoint', 'pot_w8'):
                values = arrays[name+'_linear']
                shape = old['variants'][name]['shape']
                assert values.ndim == 1 and len(values) == min(shape)
                assert np.isfinite(values).all() and (values >= 0).all()
                assert (values[1:] >= values[:-1]).all()
                exact = [F(float(v)) for v in values]
                budget = spectral_rank_budget(exact)
                record['variants'][name] = dict(shape=shape, eigenvalues=len(values),
                    spectrum_identity=array_identity(values), **budget,
                    stable_rank_decimal=float(F(budget['stable_rank'])) if budget['stable_rank'] else None,
                    rank2_tail_to_spectral_decimal=float(F(budget['rank2_tail_to_spectral']))
                        if budget['rank2_tail_to_spectral'] else None)
                checked += 1
        report['cases'].append(record)
        save_report(args.output / 'report.json', report)
        print(json.dumps(dict(index=old['index'], variants=record['variants'])), flush=True)
    assert checked == 16 and len(report['cases']) == 8
    report.update(status='complete', spectra_checked=checked,
        rank2_opportunity_count=sum(v['rank2_strict_improvement_possible']
            for c in report['cases'] for v in c['variants'].values()))
    save_report(args.output / 'report.json', report)
    archive.close()


if __name__ == '__main__':
    main()
