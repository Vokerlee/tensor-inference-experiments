"""PRIVATE universal fixed A4/A6/A8 screen, not an online precision controller."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
import coherent46_receiver as receiver
from complex_winograd import ORBITS
from experiment_evidence import source_provenance, save_report
from frozen_spatial_inputs import operators

root = Path.cwd()
torch.set_num_threads(2)
work = root / 'results/spatial-winograd-digits-20261205/report.json'
sources = sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == root / 'scripts'})
folder = root / 'results/activation-precision-headroom-private-20261208'
report = dict(status='running', **source_provenance(root, sources), prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), work_report_sha256=digest(work), operators=[], limitations=[
    'PRIVATE first4 frozen regions of12 unique saved SANA convolution geometries. Same prepared W8 codes/scales, typed FP16 state, order and inverse in every case. No new models/captures/output tensor archives.',
    'Universal fixed A4/A6/A8 controls test whether weaker activation precision has useful headroom; no per-network calibration, online mode selector, energy result or novelty claim.',
    'Selected packed orbits use two component-max codes; fallbacks use coherent signed-minus codes with one rounding-LSB guard. Diagnostic source overrides have a DIFFERENT logical grid/schema. No old three-code headers are exported or claimed audited.',
    'Native execution still uses INT8 buffers and K256/N128 dots. Lower-bit values do NOT double K, reduce actual payload automatically, or prove bit-gating circuitry. Packed storage, decoding, observers, ISA and energy would need separate designs.',
    'The current8 baseline is the original coherent source guard on the already packed receiver. Component8 is the stronger standard full-range control. Lower bits must be compared to both; source changes may interact non-monotonically with fixed weight/state error.',
])
folder.mkdir(exist_ok=False)
save_report(folder / 'report.json', report)


def scaled(values, limit, maximum=None):
    if maximum is None:
        maximum = np.max(np.abs(values), axis=-1)
    ideal = np.where(maximum > 0, maximum.astype(np.float64) / limit, 1)
    steps = ideal.astype(np.float32)
    steps = np.where(steps.astype(np.float64) < ideal, np.nextafter(steps, np.float32(np.inf)), steps)
    assert np.isfinite(steps).all() and np.all(steps >= np.finfo(np.float32).tiny)
    return np.rint(values / steps[:, None]).astype(np.int32), steps


seen = set()
for identity, data, weight, bias in operators(root, work):
    channels = weight.shape[1]
    key = identity['capture'], channels, len(weight)
    if key in seen:
        continue
    seen.add(key)
    if len(seen) > 12:
        break
    prepared = receiver.prepare(weight, bias, sign=-1, weight_guard='sum-aware', product_layout='packed-components-v1')
    patches, target = data['patches'][:4], data['reference_fp64'][:4]
    options = dict(source_guard='sum-aware', state_format='fp16', inverse_layout='ordered-column-rows')
    baseline = receiver.replay(patches, prepared, **options)
    record = dict(**identity, shape=list(patches.shape), selected_orbits=[list(key) for key in sorted(prepared.packed_orbits)], cases={})

    def result_case(result):
        error = result.output.astype(np.float64) - target
        return dict(output=array_identity(result.output), output_sse=float(np.square(error).sum()), reference_energy=float(np.square(target).sum()), output_max_abs=float(np.abs(error).max()), work=result.work)

    record['cases']['current8'] = result_case(baseline)
    for bits in (8, 6, 4):
        original = receiver._encode
        order = iter((first, i, j) for first in range(0, channels, 256) for i, j, _ in ORBITS)
        limit = (1 << (bits - 1)) - 1

        def encode(values, guard, real, *, sign=1):
            key = next(order)
            assert sign == -1 and guard == 'sum-aware'
            size, rows, k = values.size, len(values), values.shape[-1]
            if real:
                codes, steps = scaled(values.real, limit)
                forms = (codes,)
                extra, count, comparisons = 0, 1, rows * (k - 1)
            elif key in prepared.packed_orbits:
                all_codes, steps = scaled(np.concatenate((values.real, values.imag), axis=1), limit)
                forms = all_codes[:, :k], all_codes[:, k:]
                extra, count, comparisons = 0, 2, rows * (2 * k - 1)
            else:
                maximum = np.maximum(np.maximum(np.abs(values.real), np.abs(values.imag)), np.abs(values.real - values.imag)).max(axis=-1)
                _, steps = scaled(values.real, limit - 1, maximum)
                ar = np.rint(values.real / steps[:, None]).astype(np.int32)
                ai = np.rint(values.imag / steps[:, None]).astype(np.int32)
                forms = ar, ai, ar - ai
                extra, count, comparisons = 1, 3, 2 * size + rows * (k - 1)
            assert all(np.abs(code).max(initial=0) <= limit for code in forms)
            return tuple(code.astype(np.int8) for code in forms), steps, dict(
                observer_scalar_additions=extra * size, observer_scalar_absolute_values=(1 if real else 2 + extra) * size,
                observer_scalar_maximum_comparisons=comparisons, integer_code_sum_additions=extra * size,
                source_code_values=count * size, source_scale_values=rows,
                scalar_divisions=(1 if real else 2) * size, scalar_roundings=(1 if real else 2) * size,
            )

        receiver._encode = encode
        try:
            result = receiver.replay(patches, prepared, **options)
            assert next(order, None) is None
        finally:
            receiver._encode = original
        if bits == 8 and not prepared.packed_orbits:
            assert array_identity(result.output) == array_identity(baseline.output)
        record['cases']['component' + str(bits)] = result_case(result)
    report['operators'].append(record)
    save_report(folder / 'report.json', report)
    print('ACTIVATION_HEADROOM', len(report['operators']), identity['layer'], {name: case['output_sse'] / record['cases']['current8']['output_sse'] for name, case in record['cases'].items()}, flush=True)
assert len(report['operators']) == 12
report['status'] = 'complete'
report['summary'] = dict(operator_cases=48, operators=12, universal_activation_bits=[4, 6, 8], fixed_prepared_weight_bits=8)
save_report(folder / 'report.json', report)
print('ACTIVATION_HEADROOM_COMPLETE', report['summary'], flush=True)
