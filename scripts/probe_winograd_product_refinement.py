"""Screen shared-product refinement on existing complete frozen operators.

No inference, new capture or downloaded weights. Oracle quality selections
are references, not an implemented hardware guard or a task-quality criterion.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import source_provenance
from frozen_spatial_inputs import operators
from winograd_product_refinement import A, B, B2, B4, COMMON, evaluate, pot


ROOT = Path(__file__).resolve().parents[1]


def small_controls():
    equations = []
    for p, coarse in enumerate(COMMON):
        left, right = np.zeros(6), np.zeros(6)
        left[:4], right[2:] = B2[p], B2[p]
        assert np.array_equal(B4[coarse], A[p] * left + B[p] * right)
        equations.append(dict(coordinate=coarse, left=int(A[p]), right=int(B[p]), row=B4[coarse].tolist()))
    left = np.array([[0.25, 127.0]])
    right = np.array([[0.0, 508.0]])
    coarse = 4 * left - right
    lhs, rhs, big = pot(left, 1), pot(right, 1), pot(coarse, 1)
    direct = float(lhs.sum())
    derived = float((big.sum() + rhs.sum()) / 4)
    assert direct == 127.0 and derived == 127.25
    return dict(exact_input_row_relations=equations,
                quantized_counterexample=dict(left=left.tolist(), right=right.tolist(), coarse=coarse.tolist(),
                    encoded_left=lhs.tolist(), encoded_right=rhs.tolist(), encoded_coarse=big.tolist(),
                    direct_fine_product=direct, reconstructed_product=derived,
                    scope='one common coordinate, two channels, unit canonical weights, live POT INT8'))


def sse(values, reference):
    return np.square(values.astype(np.float64) - reference).sum((1, 2, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'results/spatial-winograd-digits-20261205/report.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, 'winograd_product_refinement.py',
                                          'frozen_spatial_inputs.py', 'array_evidence_audit.py', 'experiment_evidence.py'))
    args.output.resolve().relative_to(ROOT / 'results')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', **provenance, scope=__doc__,
                  work_report=str(args.work.resolve().relative_to(ROOT)), work_report_sha256=digest(args.work),
                  small_controls=small_controls(), operators=[],
                  limitations=[
                      'Transforms use ordered FP64 first-axis then second-axis sums, including zero terms; reassociation is not the same numerical contract',
                      'Canonical shared kernel weights and inverse normalization change the historical arithmetic contract',
                      'K128/N128 grouped BF16/POT-INT8 operands; FP64 products/inverse are numerical diagnostics, not a native device',
                      'Reference-based region selection is an unavailable oracle; no cheap live guard implemented',
                      'Coordinate counts omit transforms, state, ports, context reloads and decision costs',
                      'Frozen isolated operators do not establish changed-trajectory task quality or target energy',
                  ])
    path = args.output / 'report.json'
    for identity, data, weight, bias in operators(ROOT, args.work):
        reference = data['reference_fp64']
        record = dict(**identity, shape=list(data['patches'].shape), output_shape=list(reference.shape),
                      reference_region_energy=np.square(reference).sum((1, 2, 3)).tolist(), modes={})
        for mode in ('bf16', 'int8'):
            outputs, algebra = evaluate(data['patches'], weight, mode=mode)
            if bias is not None:
                outputs = {key: value + bias[None, :, None, None] for key, value in outputs.items()}
            errors = {key: sse(value, reference) for key, value in outputs.items()}
            fine, coarse, refined = errors['fine'], errors['coarse'], errors['refine_missing0']
            curves = []
            for tolerance in (1, 2, 4, 8):
                coarse_fail = coarse > tolerance * fine
                refined_fail = coarse_fail & (refined > tolerance * fine)
                rows = len(coarse)
                curves.append(dict(tolerance_times_fine_sse=tolerance, regions=rows,
                    coarse_fallbacks=int(coarse_fail.sum()), additional_final_fallbacks=int(refined_fail.sum()),
                    coordinate_products_reuse=int(36 * rows + 48 * coarse_fail.sum() + 16 * refined_fail.sum()),
                    coordinate_products_naive=int(36 * rows + 64 * coarse_fail.sum()),
                    coordinate_products_preselected=int(36 * rows + 28 * coarse_fail.sum()),
                    coordinate_products_always_fine=64 * rows,
                    oracle_sse=np.where(coarse_fail, np.where(refined_fail, fine, refined), coarse).tolist()))
            record['modes'][mode] = dict(algebra=algebra,
                cases={key: dict(region_sse=errors[key].tolist(), output_identity=array_identity(value))
                       for key, value in outputs.items()},
                historical_bf16={f'f{tile}': sse(outputs[name], data[f'f{tile}-bf16-output']).tolist()
                                 for name, tile in (('coarse', 4), ('fine', 2))},
                oracle_curves=curves)
        report['operators'].append(record)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(operator=len(report['operators']), layer=identity['layer'])), flush=True)
    assert len(report['operators']) == 48
    report['status'] = 'complete'
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='complete', operators=48)))


if __name__ == '__main__':
    main()
