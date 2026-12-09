"""Verify the portable capsule, exact original archives and stored ledgers."""

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def audit():
    folder = Path(__file__).resolve().parent
    manifest = json.loads((folder / 'manifest.json').read_text())
    capsule = folder / 'evidence.zip'
    assert sha256(capsule.read_bytes()) == manifest['capsule_sha256']
    vectors = 0
    with zipfile.ZipFile(capsule) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        assert set(archive.namelist()) == set(manifest['members'])
        for name, metadata in manifest['members'].items():
            data = archive.read(name)
            assert len(data) == metadata['bytes'] and sha256(data) == metadata['sha256']
        report = json.loads(archive.read('results/report.json'))
        assert report['status'] == 'complete'
        index = json.loads(archive.read('results/array-index.json'))
        names = ('rne', 'independent', 'common', 'equality', 'budget', 'sorted_oracle', 'budget_rne_guard')
        totals = {mode: {name: dict(sse=[], bytes=np.zeros(4, dtype=np.uint64)) for name in names}
                  for mode in ('independent_scales', 'shared_scale')}
        for call in report['calls']:
            description = index[call['statistics']]
            payload = {}
            for key, entry in description['arrays']:
                value = np.load(io.BytesIO(archive.read(entry['member'])), allow_pickle=False)
                if entry['repeat']:
                    value = np.repeat(value[None], entry['repeat'], axis=0)
                payload[key] = value
            original = io.BytesIO()
            np.savez_compressed(original, **payload)
            assert sha256(original.getvalue()) == call['statistics_sha256'] == description['sha256']
            for mode in totals:
                prefix = mode + '_'
                stored = {key[len(prefix):]: value for key, value in payload.items() if key.startswith(prefix)}
                assert np.all(stored['ledger_ratio'] <= 256)
                assert np.all(stored['ledger_credit'] < 2**52)
                assert np.all(stored['ledger_loss'] < 2**52)
                count = stored['rne_sse'].size
                vectors += count
                for name in names:
                    body = stored[name + '_body']
                    assert body.shape[0] == 4 and body.shape[1] == 2
                    assert np.all(body <= 256)
                    raw = body.sum(axis=1).reshape(4, -1, 16, body.shape[-1]).sum(axis=2)
                    aligned = 64 + 64 * ((raw + 63) // 64)
                    assert np.array_equal(aligned, stored[name + '_aligned_bytes'])
                    totals[mode][name]['bytes'] += aligned.sum(axis=(1, 2))
                    totals[mode][name]['sse'].append(float(stored[name + '_sse'].sum()))
                for name in ('budget', 'sorted_oracle'):
                    assert np.all(stored[name + '_sse'] <= stored['independent_sse'] + 1e-10)
                assert np.all(stored['budget_rne_guard_sse'] <= stored['rne_sse'])
        for mode, policies in totals.items():
            for name, total in policies.items():
                expected = report['totals'][mode]['policies'][name]
                assert total['bytes'].tolist() == expected['aligned_bytes_by_seed']
                # Match the producer's built-in sum, not a naive += recurrence.
                assert sum(total['sse']) == expected['expected_sse']
                assert not expected['gate_passes']
        full_audit = json.loads(archive.read('results/audit.json'))
        assert vectors == full_audit['paired_mode_vectors'] == 122880
    print(json.dumps(dict(status='complete', reconstructed_original_npz=len(index),
                          paired_mode_vectors=vectors, members=len(manifest['members']),
                          all_prespecified_gates_fail=True)))


if __name__ == '__main__':
    audit()
