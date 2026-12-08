"""PRIVATE guard screen; source-only monkeypatch is NOT the old header schema."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
import coherent46_receiver as receiver
from complex_winograd import ORBITS
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from one_sided_post_precision import encode_limit

root = Path.cwd()
torch.set_num_threads(2)
work = root / 'results/spatial-winograd-digits-20261205/report.json'
sources = sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == root / 'scripts'})
folder = root / 'results/packed-component-range-private-20261208'
report = dict(
    status='running', **source_provenance(root, sources),
    prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    work_report_sha256=digest(work), operators=[],
    limitations=[
        'PRIVATE current component-max127 guard screen on the SAME12 frozen geometries, first4 regions; only statically admitted packed orbits change activation codes. Prepared weight words/scales are unchanged.',
        'Ordinary absmax symmetric quantization is established, not a new quantizer. This asks whether the three-form signed-sum restriction wastes range after selecting the two-dot representation.',
        'Temporary source-only _encode override returns TWO logical component codes. Old three-form headers do NOT apply and are not exported or advertised as independently audited. A proper new logical grid/schema is required before promotion.',
        'Host source-SSE comparison evaluates the old encoder additionally as a measurement oracle. Its work is not a deployed extra observer; new work counters declare only the proposed two-component encoding and still do not prove physical banks, energy or latency.',
        'Frozen operator SSE is not whole-network quality, population quality, a dynamic precision policy or proof of PhD novelty. No model/capture/output-array copies.',
    ],
)
folder.mkdir(exist_ok=False)
save_report(folder / 'report.json', report)
seen = set()
for identity, data, weight, bias in operators(root, work):
    channels = weight.shape[1]
    key = identity['capture'], channels, len(weight)
    if key in seen:
        continue
    seen.add(key)
    if len(seen) > 12:
        break
    # No needless transformed-bank preparation or receiving MMA for ineligible K.
    tail = channels % 256
    if not 1 <= tail <= 128:
        continue
    prepared = receiver.prepare(weight, bias, sign=-1, weight_guard='sum-aware', product_layout='packed-components-v1')
    if not prepared.packed_orbits:
        continue
    patches = data['patches'][:4]
    target = data['reference_fp64'][:4]
    options = dict(source_guard='sum-aware', state_format='fp16', inverse_layout='ordered-column-rows')
    baseline = receiver.replay(patches, prepared, **options)
    original_encode = receiver._encode
    order = iter((first, i, j) for first in range(0, channels, 256) for i, j, _ in ORBITS)
    observed = dict(old_source_sse=0.0, component_source_sse=0.0, selected_rows=0, step_ratio_min=None, step_ratio_max=None)

    def component_encode(values, guard, real, *, sign=1):
        key = next(order)
        if key not in prepared.packed_orbits:
            return original_encode(values, guard, real, sign=sign)
        assert not real and values.shape[-1] <= 128
        old_codes, old_steps, _ = original_encode(values, guard, real, sign=sign)
        k = values.shape[-1]
        encoded = encode_limit(np.concatenate((values.real, values.imag), axis=-1), 127)
        codes = (encoded.codes[:, :k].astype(np.int8), encoded.codes[:, k:].astype(np.int8))
        for before, after, actual in zip(old_codes[:2], codes, (values.real, values.imag), strict=True):
            observed['old_source_sse'] += float(np.square(actual.astype(np.float64) - before.astype(np.float64) * old_steps[:, None]).sum())
            observed['component_source_sse'] += float(np.square(actual.astype(np.float64) - after.astype(np.float64) * encoded.steps[:, None]).sum())
        ratios = encoded.steps.astype(np.float64) / old_steps
        observed['step_ratio_min'] = min(observed['step_ratio_min'] or float('inf'), float(ratios.min()))
        observed['step_ratio_max'] = max(observed['step_ratio_max'] or 0, float(ratios.max()))
        observed['selected_rows'] += len(values)
        size, rows = values.size, len(values)
        return codes, encoded.steps, dict(
            observer_scalar_additions=0,
            observer_scalar_absolute_values=2 * size,
            observer_scalar_maximum_comparisons=rows * (2 * k - 1),
            integer_code_sum_additions=0, source_code_values=2 * size,
            source_scale_values=rows, scalar_divisions=2 * size, scalar_roundings=2 * size,
        )

    receiver._encode = component_encode
    try:
        proposed = receiver.replay(patches, prepared, **options)
        assert next(order, None) is None
    finally:
        receiver._encode = original_encode
    old_error = baseline.output.astype(np.float64) - target
    new_error = proposed.output.astype(np.float64) - target
    record = dict(
        **identity, tested_shape=list(patches.shape), selected_orbits=[list(key) for key in sorted(prepared.packed_orbits)], source=observed,
        baseline_output_sse=float(np.square(old_error).sum()), component_output_sse=float(np.square(new_error).sum()),
        baseline_output_max_abs=float(np.abs(old_error).max()), component_output_max_abs=float(np.abs(new_error).max()),
        baseline_output=array_identity(baseline.output), component_output=array_identity(proposed.output), baseline_work=baseline.work, component_work=proposed.work,
    )
    report['operators'].append(record)
    save_report(folder / 'report.json', report)
    print('COMPONENT_RANGE', identity['capture'], identity['layer'], observed, record['baseline_output_sse'], record['component_output_sse'], flush=True)
assert len(report['operators']) == 3
report['status'] = 'complete'
report['summary'] = {key: sum(item[key] for item in report['operators']) for key in ('baseline_output_sse', 'component_output_sse')}
report['summary'].update({key: sum(item['source'][key] for item in report['operators']) for key in ('old_source_sse', 'component_source_sse', 'selected_rows')})
save_report(folder / 'report.json', report)
print('COMPONENT_RANGE_COMPLETE', report['summary'], flush=True)
