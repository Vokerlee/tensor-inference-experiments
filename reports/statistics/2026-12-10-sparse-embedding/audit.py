"""Hash-check and replay preserved native results without a GPU or models."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

import numpy as np


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def audit():
    folder = Path(__file__).resolve().parent
    manifest = json.loads((folder / 'manifest.json').read_text())
    capsule = folder / 'evidence.zip'
    assert sha256(capsule.read_bytes()) == manifest['capsule_sha256']
    with zipfile.ZipFile(capsule) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        assert set(archive.namelist()) == set(manifest['members'])
        for name, metadata in manifest['members'].items():
            value = archive.read(name)
            assert len(value) == metadata['bytes'] and sha256(value) == metadata['sha256']
        for virtual, member in manifest['files'].items():
            path = PurePosixPath(virtual)
            assert not path.is_absolute() and '..' not in path.parts
            assert member in manifest['members']
        for run in manifest['runs'].values():
            for binding in run.get('sources', {}).values():
                assert sha256(archive.read(binding['member'])) == binding['sha256']
        namespace = dict(__name__='preserved_sparse_audit')
        source = archive.read(manifest['files']['source/audit_sparse_embedding.py'])
        exec(compile(source, 'preserved_audit_sparse_embedding.py', 'exec'), namespace)
        total = 0
        with tempfile.TemporaryDirectory(prefix='sparse-embedding-audit-') as name:
            temporary = Path(name)
            for virtual, member in manifest['files'].items():
                if virtual.startswith('data/'):
                    path = temporary / virtual
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.read(member))
            for label, run in manifest['runs'].items():
                directory = temporary / 'data' / label
                if run['status'] != 'complete':
                    continue
                namespace['stage'].cache_clear()
                namespace['audit'](directory)
                report = json.loads((directory / 'report.json').read_text())
                receipt = json.loads((directory / 'independent-audit.json').read_text())
                total += receipt['model_output_words']
                with np.load(directory / 'outputs.npz', allow_pickle=False) as data:
                    output = data['outputs'].view(np.uint32)
                for index, record in enumerate(report['records']):
                    if 'expected_path_values' in record:
                        for path, number in enumerate(record['expected_path_values']):
                            expected = np.full((32, 4), number, dtype=np.float32).view(np.uint32)
                            np.testing.assert_array_equal(output[index, path], expected)
            bad = temporary / 'data' / 'failed-layout'
            with np.load(bad / 'inputs.npz', allow_pickle=False) as data:
                malformed = data['words'][0]
            try:
                namespace['fragments'](malformed)
            except AssertionError as error:
                assert 'expanded A' in str(error)
            else:
                raise AssertionError('historical layout failure not detected')
        assert total == 667776
    print(json.dumps(dict(status='complete', native_output_words=total,
                          all_member_hashes_checked=True, historical_failure_retained=True)))


if __name__ == '__main__':
    audit()
