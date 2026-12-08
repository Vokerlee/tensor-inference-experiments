"""PRIVATE current-forward precision curves; fixed controls, not a new policy."""
from functools import partial
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
import coherent46_receiver as receiver
from complex_winograd import ORBITS
from cpu_sana_axis_sharing import modified
from cpu_sana_decoder import load_decoder
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import SANA
from probe_cpu_sana_quantization import score

root = Path.cwd()
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
reference_path = root / 'results/cpu-sana-reference128-20261206/report.json'
scope_path = root / 'results/packed-inverse-full24-scope-20261208/report.json'
history_path = root / 'reports/statistics/2026-12-08-packed-components-receiver/results/packed-receiver-current24-20261208/report.json.gz'
reference, scope = json.loads(reference_path.read_text()), json.loads(scope_path.read_text())
history = json.loads(gzip.decompress(history_path.read_bytes()))
old = next(c for c in history['cases'] if c['case'] == 'coherent46-components-fp16')
assert reference['status'] == scope['status'] == history['status'] == 'complete'
assert scope['reference_sha256'] == digest(reference_path)
arrays = reference_path.parent / reference['arrays']
assert digest(arrays) == reference['arrays_sha256']
with np.load(arrays, allow_pickle=False) as data:
    inputs, expected = data['input'].copy(), data['raw'].copy()
assert inputs.shape == (32, 4, 4) and expected.shape == (1, 3, 128, 128)
names = scope['selected_layers']
assert len(names) == 24 and names == history['selected_layers']
folder = local_checkpoint(*SANA) / 'vae'
for name in ('config.json', 'diffusion_pytorch_model.safetensors'):
    assert digest(folder / name) == reference['checkpoint']['files_sha256']['vae/' + name]
sources = sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == root / 'scripts'})
provenance = source_provenance(root, sources)
out = root / 'results/current-activation-bit-quality-private-20261208'
out.mkdir(exist_ok=False)
report = dict(status='running', **provenance, prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), reference_sha256=digest(reference_path), scope_sha256=digest(scope_path), original_current_campaign_sha256=digest(history_path), selected_layers=names, cases=[], limitations=[
    'Complete128px decoder on one old central latent crop,24 ordinary3x3 layers. No new input/model/capture/output-array archive. Not whole1024px generation, semantic quality or a population study.',
    'Universal fixed source A8/A6/A4 controls with W8, FP16 state and original order; no offline per-network activation calibration or online selector. Smaller codes still execute native INT8 K256/N128; no energy or automatic throughput claim.',
    'Temporary per-replay source override emits a DIFFERENT logical grid, including two component forms for selected packed orbits. No old three-code headers are exported or advertised independently audited.',
    'current8 must reproduce the historical full-current output and24 layer paths. component8 is a stronger full-range control, followed by matched component6/component4 guards. Current propagated inputs and extrema are recomputed independently in every forward.',
])
save_report(out / 'report.json', report)
decoder, report['decoder_loading'] = load_decoder(folder)
tensor = torch.from_numpy(inputs[None]).bfloat16()


def steps(values, limit, maximum=None):
    maximum = np.max(np.abs(values), axis=-1) if maximum is None else maximum
    ideal = np.where(maximum > 0, maximum.astype(np.float64) / limit, 1)
    scale = ideal.astype(np.float32)
    scale = np.where(scale.astype(np.float64) < ideal, np.nextafter(scale, np.float32(np.inf)), scale)
    assert np.isfinite(scale).all() and np.all(scale >= np.finfo(np.float32).tiny)
    return scale


def replay_bits(patches, prepared, *, bits, **kwargs):
    original = receiver._encode
    order = iter((first, i, j) for first in range(0, prepared.channels, 256) for i, j, _ in ORBITS)
    limit = (1 << (bits - 1)) - 1

    def encode(values, guard, real, *, sign=1):
        key = next(order)
        assert guard == 'sum-aware' and sign == -1
        if bits == 8 and key not in prepared.packed_orbits:
            return original(values, guard, real, sign=sign)
        size, rows, k = values.size, len(values), values.shape[-1]
        if real:
            scale = steps(values.real, limit)
            forms = (np.rint(values.real / scale[:, None]).astype(np.int32),)
            extra, count, comparisons = 0, 1, rows * (k - 1)
        elif key in prepared.packed_orbits:
            combined = np.concatenate((values.real, values.imag), axis=1)
            scale = steps(combined, limit)
            codes = np.rint(combined / scale[:, None]).astype(np.int32)
            forms = codes[:, :k], codes[:, k:]
            extra, count, comparisons = 0, 2, rows * (2 * k - 1)
        else:
            maximum = np.maximum(np.maximum(np.abs(values.real), np.abs(values.imag)), np.abs(values.real - values.imag)).max(axis=-1)
            scale = steps(values.real, limit - 1, maximum)
            ar = np.rint(values.real / scale[:, None]).astype(np.int32)
            ai = np.rint(values.imag / scale[:, None]).astype(np.int32)
            forms = ar, ai, ar - ai
            extra, count, comparisons = 1, 3, 2 * size + rows * (k - 1)
        assert all(np.abs(code).max(initial=0) <= limit for code in forms)
        return tuple(code.astype(np.int8) for code in forms), scale, dict(observer_scalar_additions=extra * size, observer_scalar_absolute_values=(1 if real else 2 + extra) * size, observer_scalar_maximum_comparisons=comparisons, integer_code_sum_additions=extra * size, source_code_values=count * size, source_scale_values=rows, scalar_divisions=(1 if real else 2) * size, scalar_roundings=(1 if real else 2) * size)

    receiver._encode = encode
    try:
        result = receiver.replay(patches, prepared, **kwargs)
        assert next(order, None) is None
        return result
    finally:
        receiver._encode = original


with torch.inference_mode():
    native = decoder(tensor).float().numpy()
    assert array_identity(native) == array_identity(expected)
    report['native_words_exact'] = True
    del native
    for label, bits in (('current8', None), ('component8', 8), ('component6', 6), ('component4', 4)):
        case = dict(case=label, status='running', calls=[])
        report['cases'].append(case)

        def progress():
            save_report(out / 'report.json', report)
            print('CURRENT_BIT_LAYER', label, len(case['calls']), flush=True)

        run = receiver.replay if bits is None else partial(replay_bits, bits=bits)
        try:
            with modified(decoder, names, case['calls'], axis='row', mode='coherent46', precombine=False, regions_per_batch=16,
                          prepare_policy=partial(receiver.prepare, weight_guard='sum-aware', sign=-1, product_layout='packed-components-v1'),
                          run_policy=partial(run, source_guard='sum-aware', state_format='fp16', inverse_layout='ordered-column-rows'), progress=progress):
                value = decoder(tensor).float().numpy()
        except (ValueError, ArithmeticError) as error:
            case.update(status='rejected', error_type=type(error).__name__, error=str(error))
            save_report(out / 'report.json', report)
            print('CURRENT_BIT_REJECTED', label, str(error), flush=True)
            continue
        assert len(case['calls']) == len(names)
        case.update(status='complete', output_identity=array_identity(value), vs_native=score(value, expected))
        if label == 'current8':
            assert case['output_identity'] == old['output_identity']
            assert [(r['layer'], r['input_identity'], r['output_identity']) for r in case['calls']] == [(r['layer'], r['input_identity'], r['output_identity']) for r in old['calls']]
            case['historical_words_and_all_layer_paths_exact'] = True
        save_report(out / 'report.json', report)
        print('CURRENT_BIT_RESULT', label, case['vs_native'], flush=True)
        del value
report['status'] = 'complete'
report['case_statuses'] = {case['case']: case['status'] for case in report['cases']}
save_report(out / 'report.json', report)
print('CURRENT_BIT_COMPLETE', report['case_statuses'], flush=True)
