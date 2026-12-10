"""Replay saved statistics and decisions, not unavailable raw neural inputs."""
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

folder = Path(__file__).resolve().parent
manifest = json.loads((folder / 'manifest.json').read_text())
archive = folder / 'evidence.zip'
assert sha256(archive.read_bytes()).hexdigest() == manifest['capsule_sha256']
with zipfile.ZipFile(archive) as source:
    assert set(source.namelist()) == set(manifest['members'])
    for name, expected in manifest['members'].items():
        assert sha256(source.read(name)).hexdigest() == expected
    prefix = manifest['result_directory'] + '/'
    report = json.loads(source.read(prefix + 'report.json'))
    assert report['status'] == 'complete' and len(report['cases']) == 20
    totals = defaultdict(int)
    for row in report['cases']:
        raw = source.read(prefix + row['statistics'])
        assert sha256(raw).hexdigest() == row['statistics_sha256']
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            norm = data['reference_squared']
            error = data['actual_error_squared']
            residual = data['source_delta_squared']
            gram = data['gram']
            assert gram.shape == (128, 128)
            assert error.shape == residual.shape == (3, len(norm))
            assert np.all(norm >= 0) and np.all(error >= 0) and np.all(residual >= 0)
            ideal = np.linalg.eigvalsh(gram)[-1]
            gershgorin = np.abs(gram).sum(axis=1).max()
            np.testing.assert_allclose(ideal, row['ideal_spectral_squared'], rtol=1e-10, atol=0)
            assert gershgorin == row['gershgorin_squared']
            for curve in row['curves']:
                threshold = curve['relative_budget'] ** 2 * norm[None]
                actual = error <= threshold
                ideal_allowed = row['ideal_spectral_squared'] * residual <= threshold
                bound_allowed = gershgorin * residual <= threshold
                assert actual.sum(axis=1).tolist() == curve['actual_feasible_rows']
                assert ideal_allowed.sum(axis=1).tolist() == curve['ideal_denominator_admissions']
                assert bound_allowed.sum(axis=1).tolist() == curve['gershgorin_denominator_admissions']
                assert not np.any(ideal_allowed & ~actual)
                assert not np.any(bound_allowed & ~actual)
                fixed = next((bits for index, bits in enumerate((4, 6, 8)) if actual[index].all()), 16)
                assert fixed == curve['best_static_precision_for_saved_rows']
            totals[row['network']] += len(norm)
    assert sum(totals.values()) == 1888
    print(json.dumps(dict(status='complete', saved_statistics_cases=20, rows=dict(totals),
                          scope='Saved-statistics consistency only; full Torch replay receipt is retained separately')))
