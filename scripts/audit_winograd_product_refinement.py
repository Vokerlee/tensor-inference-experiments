"""Independent numerical replay of the shared-product refinement screen.

Uses separate transform contraction, quantizer, products and additive output
correction; never imports the refinement producer or its numerical helpers.
Only existing owned inputs/weights are read. No full-network/energy certificate.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import source_provenance
from frozen_spatial_inputs import operators


ROOT = Path(__file__).resolve().parents[1]
INPUT2 = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], dtype=np.float64)
INPUT4 = np.array([[4, 0, -5, 0, 1, 0], [0, -4, -4, 1, 1, 0],
                   [0, 4, -4, -1, 1, 0], [0, -2, -1, 2, 1, 0],
                   [0, 2, -1, -2, 1, 0], [0, 4, 0, -5, 0, 1]], dtype=np.float64)
KERNEL = np.array([[1, 0, 0], [1, 1, 1], [1, -1, 1], [1, 2, 4], [1, -2, 4], [0, 0, 1]], dtype=np.float64)
SHARED = (0, 1, 2, 5)
OUTPUT2 = np.array([[1, .5, .5, 0], [0, .5, -.5, -1]])
OUTPUT4 = np.array([[.25, -1/6, -1/6, 1/24, 1/24, 0],
                    [0, -1/6, 1/6, 1/12, -1/12, 0],
                    [0, -1/6, -1/6, 1/6, 1/6, 0],
                    [0, -1/6, 1/6, 1/3, -1/3, 1]])


def rounded(values, mode, axis):
    if mode == 'bf16':
        raw = values.astype(np.float32).view(np.uint32)
        hi, lo = raw >> 16, raw & 65535
        hi += (lo > 32768) | ((lo == 32768) & ((hi & 1) != 0))
        return (hi << 16).view(np.float32).astype(np.float64)
    maximum = np.max(np.abs(values), axis=axis, keepdims=True)
    scale = np.exp2(np.ceil(np.log2(np.where(maximum > 0, maximum / 127, 1))))
    scale = np.where(maximum > 127 * scale, 2 * scale, scale)
    scale = np.where((maximum > 0) & (maximum <= 127 * scale / 2), scale / 2, scale)
    assert np.all(maximum <= 127 * scale)
    assert np.all((maximum == 0) | (maximum > 127 * scale / 2))
    ratio = values / scale
    integral = np.floor(np.abs(ratio))
    fraction = np.abs(ratio) - integral
    magnitude = integral + ((fraction > .5) | ((fraction == .5) & (integral % 2 == 1)))
    return np.copysign(magnitude, ratio) * scale


def multiply(left, right, mode):
    value = np.zeros((len(left), right.shape[1]))
    for k in range(0, right.shape[0], 128):
        encoded = rounded(left[:, k:k + 128], mode, 1)
        for n in range(0, right.shape[1], 128):
            rhs = rounded(right[k:k + 128, n:n + 128], mode, None)
            value[:, n:n + 128] += np.dot(encoded, rhs)
    return value


def input_plane(source, row, column):
    # Replay the declared ordered graph, not a mathematically reassociated dot.
    intermediate = np.zeros(source.shape[:-2] + (source.shape[-1],))
    for index in range(source.shape[-2]):
        intermediate = np.add(intermediate, np.multiply(source[..., index, :], row[index]))
    output = np.zeros(source.shape[:-2])
    for index in range(source.shape[-1]):
        output = np.add(output, np.multiply(intermediate[..., index], column[index]))
    return output


def spatial(planes, output):
    result = np.zeros((*planes.shape[2:], len(output), len(output)))
    for i in range(len(planes)):
        for j in range(len(planes)):
            result += planes[i, j, ..., None, None] * np.outer(output[:, i], output[:, j])
    return result


def replay(patches, weights, mode):
    coarse = np.empty((6, 6, len(patches), len(weights)))
    fine = np.empty((4, 4, 4, len(patches), len(weights)))
    for i in range(6):
        for j in range(6):
            rhs = input_plane(weights, KERNEL[i], KERNEL[j]).T
            coarse[i, j] = multiply(input_plane(patches, INPUT4[i], INPUT4[j]), rhs, mode)
            if i in SHARED and j in SHARED:
                p, q = SHARED.index(i), SHARED.index(j)
                for t, (y, x) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
                    fine[t, p, q] = multiply(input_plane(patches[..., y:y+4, x:x+4], INPUT2[p], INPUT2[q]), rhs, mode)
    tiles = [spatial(fine[t], OUTPUT2) for t in range(4)]
    all_fine = np.concatenate((np.concatenate(tiles[:2], axis=-1), np.concatenate(tiles[2:], axis=-1)), axis=-2)
    outputs = dict(fine=all_fine, coarse=spatial(coarse, OUTPUT4))
    sign = np.array([1, -1, -1, 1])
    c = np.outer(sign, sign)
    factors = np.stack((16*c, -4*c, -4*c, c))
    gap = coarse[np.ix_(SHARED, SHARED)] - sum(factors[t, :, :, None, None] * fine[t] for t in range(4))
    for t, (y, x) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
        changed = all_fine.copy()
        changed[..., y:y+2, x:x+2] += spatial(gap / factors[t, :, :, None, None], OUTPUT2)
        outputs[f'refine_missing{t}'] = changed
    return outputs, float(np.square(gap).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, 'frozen_spatial_inputs.py',
                                          'array_evidence_audit.py', 'experiment_evidence.py'))
    report = json.loads((args.evidence / 'report.json').read_text())
    assert report['status'] == 'complete' and not report['experiments']['dirty']
    work = ROOT / report['work_report']
    assert digest(work) == report['work_report_sha256']
    totals = {mode: dict(sse={}, energy=0., curves={}) for mode in ('bf16', 'int8')}
    checked = 0
    for record, (identity, data, weight, bias) in zip(report['operators'], operators(ROOT, work), strict=True):
        assert all(record[key] == value for key, value in identity.items())
        reference = data['reference_fp64']
        for mode, saved in record['modes'].items():
            outputs, gap = replay(data['patches'].astype(np.float64), weight.astype(np.float64), mode)
            if not np.isclose(gap, saved['algebra']['common_product_gap_sse'], rtol=2e-10, atol=1e-25):
                diagnostic = dict(operator=identity, mode=mode, gap_actual=gap,
                                  gap_expected=saved['algebra']['common_product_gap_sse'],
                                  case_sse_actual={key: float(np.square(value + (bias[None, :, None, None] if bias is not None else 0) - reference).sum()) for key, value in outputs.items()},
                                  case_sse_expected={key: sum(value['region_sse']) for key, value in saved['cases'].items()})
                (args.evidence / 'audit-failure.json').write_text(json.dumps(diagnostic, indent=2) + '\n')
                raise AssertionError('independent product gap differs; preserved diagnostic, no tolerance relaxation')
            for key, value in outputs.items():
                if bias is not None:
                    value += bias[None, :, None, None]
                errors = np.square(value - reference).sum((1, 2, 3))
                assert np.allclose(errors, saved['cases'][key]['region_sse'], rtol=2e-10, atol=1e-25)
                totals[mode]['sse'][key] = totals[mode]['sse'].get(key, 0.) + float(errors.sum())
                checked += errors.size
            totals[mode]['energy'] += float(np.square(reference).sum())
            errors = {key: np.array(item['region_sse']) for key, item in saved['cases'].items()}
            for item in saved['oracle_curves']:
                tolerance = item['tolerance_times_fine_sse']
                fail = errors['coarse'] > tolerance * errors['fine']
                again = fail & (errors['refine_missing0'] > tolerance * errors['fine'])
                rows = len(fail)
                assert item['coarse_fallbacks'] == int(fail.sum())
                assert item['additional_final_fallbacks'] == int(again.sum())
                expected = dict(coordinate_products_reuse=int(36*rows+48*fail.sum()+16*again.sum()),
                                coordinate_products_naive=int(36*rows+64*fail.sum()),
                                coordinate_products_preselected=int(36*rows+28*fail.sum()),
                                coordinate_products_always_fine=64*rows)
                assert all(item[key] == value for key, value in expected.items())
                counter = totals[mode]['curves'].setdefault(str(tolerance), dict(regions=0, coarse_fallbacks=0, additional_final_fallbacks=0, **{key: 0 for key in expected}))
                for key in counter:
                    counter[key] += item[key]
    for record in totals.values():
        record['relative_l2'] = {key: float(np.sqrt(value / record['energy'])) for key, value in record['sse'].items()}
    result = dict(status='complete', **provenance, operators=len(report['operators']), region_error_records_checked=checked,
                  independent_transform_quantizer_product_and_inverse=True,
                  norm_comparison_tolerance='rtol2e-10/atol1e-25 for offline SSE replay; not a target-device tolerance',
                  totals=totals, full_network_quality_or_energy_checked=False)
    (args.evidence / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
