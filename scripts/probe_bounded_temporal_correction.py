#!/usr/bin/env python3
"""Screen bounded corrections on preserved native video activation samples."""

import argparse
from pathlib import Path
import json

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open
import torch

from activation_pilot import ROOT, ENGINE, digest, revision, write_json
from bounded_temporal_correction import evaluate, plan, prepare_weights, select
from common_weight_scale import slice_weights
from factored_temporal import evaluate as direct
from temporal_convolution import prepare
from temporal_source_screen import encode_source


SOURCES = ('probe_bounded_temporal_correction.py', 'bounded_temporal_correction.py',
           'common_weight_scale.py', 'block_scale_formats.py', 'factored_temporal.py',
           'hybrid_temporal.py', 'headroom_temporal.py', 'temporal_convolution.py',
           'temporal_source_screen.py', 'two_tap_temporal.py', 'zero_aware_temporal.py',
           'exact_temporal_winograd.py', 'probe_temporal_weight_guard.py',
           'winograd_input_encoding.py', 'winograd_streaming.py', 'activation_pilot.py')


def arrays_witness(codes, exponents, weights, row, group, cap):
    start, end = group * 256, (group + 1) * 256
    source = codes[:, row:row + 1, start:end]
    scale = exponents[:, row:row + 1, group:group + 1]
    current = slice_weights(weights, group)
    actual, stats = evaluate(source, scale, current, cap=cap)
    control, _ = direct(source, scale, current, force_direct=True)
    if actual.numpy().tobytes() != control.numpy().tobytes():
        raise ValueError('real correction witness changed complete encoded output bytes')
    active = source.ne(0).any(-1)[:, 0]
    anchor = torch.where(active, scale[:, 0, 0], 1000).min()
    aligned = source.long() << (scale - anchor)
    integer = torch.stack([sum(aligned[o + tap] @ current.codes[tap].long() for tap in range(3))
                           for o in range(2)], dim=1)
    expected = torch.ldexp(integer.float(), anchor + current.exponents[0])
    if actual.numpy().tobytes() != expected.numpy().tobytes():
        raise ValueError('real correction witness disagrees with independent integer convolution')
    return {'source_codes': source.numpy(), 'source_exponents': scale.numpy(),
            'weight_codes': current.codes.numpy(), 'weight_exponents': current.exponents.numpy(),
            'actual': actual.numpy(), 'direct': control.numpy(), 'integer_reference': expected.numpy()}, stats


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--order', action='append', choices=('channel-major', 'tap-major'))
    parser.add_argument('--cap', type=int, action='append', choices=(1, 2, 4, 8))
    parser.add_argument('--witnesses-per-layer', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.witnesses_per_layer < 0:
        parser.error('nonnegative witness limit required')
    torch.set_num_threads(4)
    capture_path = args.capture / 'report.json'
    capture = json.loads(capture_path.read_text())
    if capture['status'] != 'complete' or not capture['capture_matches_native']:
        raise ValueError('unchanged complete native video capture required')
    checkpoint = capture['checkpoint']
    weights_path = Path(hf_hub_download(checkpoint['repository'], 'vae/diffusion_pytorch_model.safetensors',
                                       revision=checkpoint['revision'], local_files_only=True))
    if digest(weights_path) != checkpoint['files_sha256']['vae/diffusion_pytorch_model.safetensors']:
        raise ValueError('checkpoint weight bytes changed')
    args.output.mkdir(parents=True, exist_ok=False)
    orders = list(dict.fromkeys(args.order or ('channel-major', 'tap-major')))
    caps = list(dict.fromkeys(args.cap or (1, 2, 4, 8)))
    report = {'schema': 1, 'kind': 'bounded-temporal-correction-source-screen', 'status': 'running',
              'experiments': revision(ROOT), 'engine': revision(ENGINE), 'torch': torch.__version__,
              'device': 'cpu', 'product_backend': 'torch-cpu-fp32-integer-oracle',
              'capture_sha256': digest(capture_path), 'checkpoint': checkpoint,
              'settings': {'K': 256, 'N': 128, 'orders': orders, 'caps': caps, 'weight_bits': 7,
                           'activation_bits': 8, 'capacity_guard': True,
                           'witnesses_per_layer_and_order': args.witnesses_per_layer},
              'source_sha256': {name: digest(ROOT / 'scripts' / name) for name in SOURCES},
              'rows': [], 'masks': [], 'witnesses': [], 'limitations': [
                  'Samples come from native inference, not changed full-model trajectories',
                  'Strong baseline is exact factor/five/direct on the same encoded tensors',
                  'Row capacity guard excludes controller, queues and nonresident full-weight setup',
                  'A five-only cold group needs two additional full-transform weight planes',
                  'Scalar corrections require accessible weight rows and a realizable vector datapath',
                  'Proof-witness comparison GEMMs are offline validation, never deployment decisions',
                  'Work, capacities and sampled fractions are not target-chip energy or speed',
                  'No new sparse decomposition or established novelty is claimed',
              ]}
    target = args.output / 'report.json'
    calls = [(index, row) for index, row in enumerate(capture['calls']) if 'arrays' in row]
    layers = list(dict.fromkeys(row['layer'] for _, row in calls))
    with safe_open(weights_path, framework='pt', device='cpu') as archive:
        for layer_index, layer in enumerate(layers):
            weight = archive.get_tensor(f'decoder.{layer}.weight').bfloat16().float()
            for order in orders:
                prepared = prepare(weight, bits=7, order=order, algorithm='hybrid')
                windows = tuple(prepare_weights(window.full, window.five) for window in prepared.windows)
                saved, witnessed = {}, 0
                for call_index, call in calls:
                    if call['layer'] != layer:
                        continue
                    path = args.capture / call['arrays']
                    if digest(path) != call['arrays_sha256']:
                        raise ValueError('native source sample changed')
                    with np.load(path, allow_pickle=False) as data:
                        samples = torch.from_numpy(data['source'].copy())
                    for pair, values in enumerate(samples):
                        if order == 'tap-major':
                            values = values.reshape(4, values.shape[1], weight.shape[1], 3, 3).permute(0, 1, 3, 4, 2).flatten(2)
                        codes, exponents = encode_source(values, 8)
                        source = plan(codes, exponents)
                        for cap in caps:
                            shape = (*source.work.shape, len(windows))
                            selected, candidates, baseline = (torch.empty(shape, dtype=dtype) for dtype in (torch.bool, torch.bool, torch.int32))
                            for column, window in enumerate(windows):
                                for group in range(shape[1]):
                                    current, candidate, work = select(source, window, group, cap=cap)
                                    selected[:, group, column], candidates[:, group, column], baseline[:, group, column] = current, candidate, work
                            actual = torch.where(selected, source.work[..., None], baseline)
                            coordinates = int(torch.where(selected, source.exceptions[..., None], 0).sum())
                            saved_vectors = int((baseline - actual).sum())
                            prefix = f'call{call_index}-pair{pair}-cap{cap}'
                            for name, value in (('selected', selected), ('candidate', candidates), ('baseline', baseline)):
                                saved[f'{prefix}-{name}'] = value.numpy()
                            saved[f'{prefix}-exceptions'] = source.exceptions.numpy()
                            saved[f'{prefix}-sparse-work'] = source.work.numpy()
                            report['rows'].append({'layer': layer, 'call': call_index, 'pair': pair, 'order': order, 'cap': cap,
                                                   'sampled_row_k_n_groups': selected.numel(), 'selected_rows': int(selected.sum()),
                                                   'candidate_rows': int(candidates.sum()), 'baseline_vectors': int(baseline.sum()),
                                                   'selected_vectors': int(actual.sum()), 'saved_vectors': saved_vectors,
                                                   'corrected_coordinates': coordinates, 'saved_lhs_capacity_bytes': saved_vectors * 256,
                                                   'weight_row_capacity_bytes': coordinates * 128, 'exception_record_bytes': coordinates * 4,
                                                   'net_row_capacity_bytes_before_cold_weights': saved_vectors * 256 - coordinates * 132,
                                                   'selected_k_n_groups': int(selected.any(0).sum())})
                            if selected.any() and witnessed < args.witnesses_per_layer:
                                row, group, column = selected.nonzero()[0].tolist()
                                payload, statistics = arrays_witness(codes, exponents, windows[column], row, group, cap)
                                witness_path = args.output / f'proof-{layer_index:03d}-{order}-{witnessed}.npz'
                                np.savez_compressed(witness_path, **payload)
                                report['witnesses'].append({'layer': layer, 'order': order, 'call': call_index, 'pair': pair,
                                                            'row': row, 'group': group, 'column': column, 'cap': cap,
                                                            'arrays': str(witness_path.resolve().relative_to(ROOT)), 'sha256': digest(witness_path),
                                                            'direct_bit_identical': True, 'integer_bit_identical': True,
                                                            'statistics': statistics})
                                witnessed += 1
                mask_path = args.output / f'masks-{layer_index:03d}-{order}.npz'
                np.savez_compressed(mask_path, **saved)
                report['masks'].append({'layer': layer, 'order': order, 'arrays': str(mask_path.resolve().relative_to(ROOT)),
                                        'sha256': digest(mask_path)})
                write_json(target, report)
                print(layer, order, 'preserved', flush=True)
    report['status'] = 'complete'
    write_json(target, report)


if __name__ == '__main__':
    main()
