"""Check preserved GLU evidence and independently count RAW stripe schedules.

Standard library only. Does not rerun the NumPy quality/product audit; that
audit requires the existing owned weights and is recorded separately.
"""

import hashlib
import json
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    manifest = json.loads((HERE / 'manifest.json').read_text())
    assert sha256((HERE / manifest['archive']).read_bytes()) == manifest['archive_sha256']
    for path, digest in manifest['derived_arrays'].items():
        assert sha256((HERE / path).read_bytes()) == digest
    for path, digest in manifest['input_sha256'].items():
        assert sha256((ROOT / path).read_bytes()) == digest
    assert sha256((ROOT / manifest['original_capture_reference']).read_bytes()) == manifest['original_capture_sha256']
    with zipfile.ZipFile(HERE / manifest['archive']) as bundle:
        assert set(bundle.namelist()) == set(manifest['members'])
        for path, digest in manifest['members'].items():
            assert sha256(bundle.read(path)) == digest
        reports = {key: json.loads(bundle.read('data/' + key + '.json'))
                   for key in ('residency', 'storage-error', 'raw-fusion')}
        for key, mapping in manifest['sources'].items():
            assert reports[key]['status'] == 'complete' and not reports[key]['experiments']['dirty']
            for name, member in mapping.items():
                assert sha256(bundle.read(member)) == reports[key]['source_sha256'][name]
        for key in ('residency', 'storage-error'):
            assert json.loads(bundle.read('data/' + key + '-audit.json'))['status'] == 'complete'
        quality = reports['storage-error']
        assert len(quality['calls']) == len(manifest['derived_arrays']) == 56
        for call in quality['calls']:
            assert manifest['derived_arrays']['derived/' + call['arrays']] == call['arrays_sha256']
        ledger, checked = [], 0
        for case in reports['raw-fusion']['cases']:
            width, height = case['width'], case['height']
            assert len(case['candidates']) == height
            for item in case['candidates']:
                stripe = item['stripe_height']
                boundaries = list(range(0, height, stripe)) + [height]
                output_rows = [width * (b - a) for a, b in zip(boundaries, boundaries[1:])]
                expansion_rows = [rows + width * ((a > 0) + (b < height))
                                  for rows, a, b in zip(output_rows, boundaries, boundaries[1:])]
                arg = [expanded * 2304 + rows * 256 + 32768 + width * 768 + 2304 + 512 + 1792
                       for rows, expanded in zip(output_rows, expansion_rows)]
                res = [rows * 4608 + expanded * 512 for rows, expanded in zip(output_rows, expansion_rows)]
                assert [c['rows'] for c in item['cohorts']] == output_rows
                assert [c['halo_rows'] for c in item['cohorts']] == expansion_rows
                assert [c['arg_bytes'] for c in item['cohorts']] == arg
                assert [c['res_bytes'] for c in item['cohorts']] == res
                assert item['feasible'] == (max(arg) <= 2097152 and max(res) <= 2097152)
                assert item['rhs_fixed_tile_bytes'] == len(output_rows) * 612 * 32768
                assert item['source_general_bytes'] == sum(expansion_rows) * 2304
                assert item['matrix_vectors'] == 405 * sum(expansion_rows) + 207 * sum(output_rows)
                assert item['matrix_lhs_bytes'] == item['matrix_vectors'] * 256
                assert item['matrix_fp32_return_bytes'] == item['matrix_vectors'] * 512
                assert item['contraction_result_write_bytes'] == sum(output_rows) * 1152 * 23 * 4
                assert item['contraction_previous_partial_read_bytes'] == sum(output_rows) * 1152 * 22 * 4
                assert item['contraction_partial_adds'] == sum(output_rows) * 1152 * 22
                checked += 1
            legal = [c for c in case['candidates'] if c['feasible']]
            best = min(legal, key=lambda c: (c['rhs_fixed_tile_bytes'] + c['source_general_bytes'], c['matrix_vectors']))
            assert best['stripe_height'] == case['minimum_general_byte_candidate']
            ledger.append(dict(tokens=width * height, stripe_height=best['stripe_height'],
                               cohorts=len(best['cohorts']), source_general_bytes=best['source_general_bytes'],
                               rhs_fixed_tile_bytes=best['rhs_fixed_tile_bytes'],
                               compared_general_bytes=best['source_general_bytes'] + best['rhs_fixed_tile_bytes'],
                               matrix_vectors=best['matrix_vectors'], peak_arg_bytes=max(c['arg_bytes'] for c in best['cohorts']),
                               peak_res_bytes=max(c['res_bytes'] for c in best['cohorts'])))
    return dict(status='complete', capsule_members=len(manifest['members']), derived_files=56,
                independently_counted_stripe_schedules=checked, selected_raw_schedules=ledger,
                full_model_quality_or_energy_verified=False)


if __name__ == '__main__':
    print(json.dumps(main()))
