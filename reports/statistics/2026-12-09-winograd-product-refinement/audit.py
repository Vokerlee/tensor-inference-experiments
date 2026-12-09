"""Verify preserved versions, exact transform algebra and oracle cost counts.

Standard library only. Numerical SSE replay with owned weights is separately
recorded and implemented in scripts/audit_winograd_product_refinement.py.
"""

from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import zipfile


HERE = Path(__file__).resolve().parent


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    manifest = json.loads((HERE / 'manifest.json').read_text())
    assert sha256((HERE / manifest['archive']).read_bytes()) == manifest['archive_sha256']
    with zipfile.ZipFile(HERE / manifest['archive']) as bundle:
        assert set(bundle.namelist()) == set(manifest['members'])
        for name, digest in manifest['members'].items():
            assert sha256(bundle.read(name)) == digest
        initial = json.loads(bundle.read('data/initial.json'))
        ordered = json.loads(bundle.read('data/ordered.json'))
        audited = json.loads(bundle.read('data/ordered-audit.json'))
        assert initial['status'] == ordered['status'] == audited['status'] == 'complete'
        assert len(initial['operators']) == len(ordered['operators']) == audited['operators'] == 48
        assert audited['region_error_records_checked'] == 9216
        for label, record in (('initial', initial), ('ordered', ordered), ('ordered-audit', audited)):
            for name, digest in record['source_sha256'].items():
                assert sha256(bundle.read(manifest['sources'][label][name])) == digest
        tables = []
        b2 = [[1,0,-1,0], [0,1,1,0], [0,-1,1,0], [0,1,0,-1]]
        b4 = [[4,0,-5,0,1,0], [0,-4,-4,1,1,0], [0,4,-4,-1,1,0],
              [0,-2,-1,2,1,0], [0,2,-1,-2,1,0], [0,4,0,-5,0,1]]
        kernel = [[1,0,0], [1,1,1], [1,-1,1], [1,2,4], [1,-2,4], [0,0,1]]
        shared = [0,1,2,5]
        o2 = [[1,F(1,2),F(1,2),0], [0,F(1,2),F(-1,2),-1]]
        o4 = [[F(1,4),F(-1,6),F(-1,6),F(1,24),F(1,24),0],
              [0,F(-1,6),F(1,6),F(1,12),F(-1,12),0],
              [0,F(-1,6),F(-1,6),F(1,6),F(1,6),0],
              [0,F(-1,6),F(1,6),F(1,3),F(-1,3),1]]
        equations = 0
        for tile, source, filt, output in ((2,b2,[kernel[i] for i in shared],o2), (4,b4,kernel,o4)):
            for y in range(tile):
                for d in range(tile+2):
                    for k in range(3):
                        assert sum(output[y][p]*source[p][d]*filt[p][k] for p in range(tile+2)) == int(d == y+k)
                        equations += 1
        for p, q in enumerate(shared):
            left, right = b2[p]+[0,0], [0,0]+b2[p]
            a = (4,-4,-4,4)[p]
            assert b4[q] == [a*x-a*y//4 for x,y in zip(left,right)]
        witness = ordered['small_controls']['quantized_counterexample']
        assert witness['direct_fine_product'] == 127 and witness['reconstructed_product'] == F(509,4)
        rounding = json.loads(bundle.read('data/rounding-diagnostic.json'))
        assert len(rounding['witnesses']) == 1
        point = rounding['witnesses'][0]
        rational = F(point['exact_fraction'])
        assert float(rational).hex() == point['nearest_fp64']
        assert float.fromhex(point['producer']) < rational < float.fromhex(point['checker'])
        assert point['producer_code_value'] == 864 and point['checker_code_value'] == 880
        for mode in ('bf16','int8'):
            mapped = {str(t): dict(reuse=0, naive=0, preselected=0, always_fine=0) for t in (1,2,4,8)}
            totals = {str(t): dict(regions=0, coarse_fallbacks=0, additional_final_fallbacks=0,
                                  coordinate_products_reuse=0, coordinate_products_naive=0,
                                  coordinate_products_preselected=0, coordinate_products_always_fine=0) for t in (1,2,4,8)}
            for record in ordered['operators']:
                k_blocks = (record['shape'][1] + 127) // 128
                n_blocks = (record['output_shape'][1] + 127) // 128
                case = record['modes'][mode]
                fine, coarse, refined = [case['cases'][name]['region_sse'] for name in ('fine','coarse','refine_missing0')]
                for curve in case['oracle_curves']:
                    t = curve['tolerance_times_fine_sse']
                    fail = [a > t*b for a,b in zip(coarse,fine,strict=True)]
                    again = [bad and a > t*b for bad,a,b in zip(fail,refined,fine,strict=True)]
                    n, p, q = len(fail), sum(fail), sum(again)
                    expected = dict(regions=n, coarse_fallbacks=p, additional_final_fallbacks=q,
                                    coordinate_products_reuse=36*n+48*p+16*q,
                                    coordinate_products_naive=36*n+64*p,
                                    coordinate_products_preselected=36*n+28*p,
                                    coordinate_products_always_fine=64*n)
                    assert all(curve[key] == value for key,value in expected.items())
                    for key,value in expected.items():
                        totals[str(t)][key] += value
                    for key in mapped[str(t)]:
                        mapped[str(t)][key] += expected['coordinate_products_' + key] * k_blocks * n_blocks
            assert totals == audited['totals'][mode]['curves']
            tables.append(dict(mode=mode, relative_l2=audited['totals'][mode]['relative_l2'], curves=totals,
                               mapped_k128_n128_vectors=mapped))
    return dict(status='complete', capsule_members=len(manifest['members']), exact_rational_convolution_equations=equations,
                ordered_region_error_records=9216, modes=tables,
                numerical_owned_weight_replay='recorded separately; not rerun by this standard-library audit',
                full_network_quality_or_energy_verified=False)


if __name__ == '__main__':
    print(json.dumps(main()))
