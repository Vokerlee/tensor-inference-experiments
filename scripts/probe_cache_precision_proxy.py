#!/usr/bin/env python3
"""Screen causal-cell precision proxies on preserved native video samples.

Extra matrix products here are OFFLINE error-evaluation oracles. Deployment
selection uses only bounded-cell source reductions, never a receiving GEMM.
This screen does not execute changed complete networks or a mixed cache reader.
"""

import argparse
import json
from math import gcd
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open
import torch

from activation_pilot import ROOT, digest, revision, write_json
from cache_error_proxy import candidates, select
from report_winograd import write_table
from screen_producer_width import sampled_pixels


SOURCES = ('probe_cache_precision_proxy.py', 'cache_error_proxy.py', 'screen_producer_width.py',
           'continuation_codec.py', 'range_class_headers.py', 'winograd_input_encoding.py', 'activation_pilot.py')


def history_cells(source, group):
    channels = source.shape[-1] // 9
    return source[:2].reshape(2, source.shape[1], channels, 3, 3).permute(0, 1, 3, 4, 2).reshape(-1, group)


def restore_history(cells, rows, channels):
    return cells.reshape(2, rows, 3, 3, channels).permute(0, 1, 4, 2, 3).reshape(2, rows, 9 * channels)


def outputs(source, weights):
    planes = weights.double().permute(2, 1, 3, 4, 0).flatten(1, 3)
    source = source.double()
    return torch.stack([sum(source[index + tap] @ planes[tap] for tap in range(3)) for index in range(2)])


def output_change(original, approximation, weights):
    planes = weights.double().permute(2, 1, 3, 4, 0).flatten(1, 3)
    difference = approximation.double() - original[:2].double()
    return torch.stack((difference[0] @ planes[0] + difference[1] @ planes[1], difference[1] @ planes[0]))


def choose(values, choices, policy, tolerance):
    if policy in ('l2', 'linf'):
        return select(values, choices, tolerance)
    bits = int(policy.removeprefix('uniform'))
    if bits == 9:
        return torch.full(values.shape[:1], 9, dtype=torch.int32), values.double(), torch.zeros(values.shape[:1])
    candidate = next(choice for choice in choices if choice.bits == bits)
    legal = torch.isfinite(candidate.relative_bound)
    return (torch.where(legal, bits, 9).int(),
            torch.where(legal[:, None], candidate.values, values.double()), candidate.relative_bound)


@torch.inference_mode()
def screen(capture_directory, output):
    torch.set_num_threads(4)
    path = capture_directory / 'report.json'
    capture = json.loads(path.read_text())
    if capture['status'] != 'complete' or not capture['capture_matches_native']:
        raise ValueError('unchanged complete native capture required')
    checkpoint = capture['checkpoint']
    weight_path = Path(hf_hub_download(checkpoint['repository'], 'vae/diffusion_pytorch_model.safetensors',
                                     revision=checkpoint['revision'], local_files_only=True))
    if digest(weight_path) != checkpoint['files_sha256']['vae/diffusion_pytorch_model.safetensors']:
        raise ValueError('checkpoint weight bytes differ')
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 1, 'kind': 'causal-cache-cell-error-proxy-screen', 'status': 'running',
              'experiments': revision(ROOT), 'torch': torch.__version__, 'device': 'cpu',
              'capture_sha256': digest(path), 'checkpoint': checkpoint,
              'source_sha256': {name: digest(ROOT / 'scripts' / name) for name in SOURCES},
              'settings': {'source_group_maximum': 128, 'widths': [3, 4, 6, 8],
                           'tolerances': [.02, .05, .1, .2], 'source9_fallback': True,
                           'descriptor_bytes_per_cell': 9, 'terminal_offset_bytes_per_call': 8},
              'rows': [], 'decisions': [], 'limitations': [
                  'Native samples are from unchanged inference, not changed full-network trajectories',
                  'Only the first two source frames of each first output pair represent retained history',
                  'Geometric padding is excluded from deduplicated rate estimates',
                  'Local output errors use offline FP64 GEMMs with native BF16 weights, not deployed A8/W7 arithmetic',
                  'Source9 fallback uses original BF16 values only as an offline oracle; a mixed reader must retain source9',
                  'The input-relative bound does not certify receiving-output or end-to-end task error',
                  'Variable code/header sizes and conservative descriptors are estimates; mixed physical packing is not implemented',
                  'Reference materializes all candidates and repeats probes for rate/oracle roles; hardware observer work must be priced',
                  'No target-chip latency, energy, full-model quality or established novelty result']}
    policies = [(f'uniform{bits}', None) for bits in (3, 4, 6, 8, 9)]
    policies += [(norm, tolerance) for norm in ('l2', 'linf') for tolerance in report['settings']['tolerances']]
    calls = [(index, call) for index, call in enumerate(capture['calls'])
             if 'arrays' in call and call['layer'].endswith(('.conv1', '.conv2'))]
    with safe_open(weight_path, framework='pt', device='cpu') as archive:
        for index, call in calls:
            sample_path = capture_directory / call['arrays']
            if digest(sample_path) != call['arrays_sha256']:
                raise ValueError('native source sample bytes differ')
            with np.load(sample_path, allow_pickle=False) as data:
                source = torch.from_numpy(data['source'][0].copy()).bfloat16()
                deduplicated = sampled_pixels(call, data, maximum_frame=2).get('interior')
            if deduplicated is None:
                continue
            channels = call['input_shape'][1]
            group = gcd(128, channels)
            unique = deduplicated.reshape(-1, group)
            cells = history_cells(source, group)
            weight = archive.get_tensor(f'decoder.{call["layer"]}.weight').bfloat16()
            reference = outputs(source, weight)
            denominator = torch.linalg.vector_norm(reference)
            probes = {norm: (candidates(cells, norm=norm), candidates(unique, norm=norm)) for norm in ('l2', 'linf')}
            preserved = {'reference_output': reference.numpy()}
            for policy, tolerance in policies:
                norm = policy if policy in probes else 'l2'
                _, approximate, _ = choose(cells, probes[norm][0], policy, tolerance)
                bits, _, bound = choose(unique, probes[norm][1], policy, tolerance)
                approximation = restore_history(approximate, source.shape[1], channels)
                change = output_change(source, approximation, weight)
                tag = policy if tolerance is None else f'{policy}-{tolerance:g}'
                preserved[tag + '-widths'] = bits.numpy()
                preserved[tag + '-input-bound'] = bound.numpy()
                preserved[tag + '-output-error'] = change.numpy()
                counts = {str(width): int((bits == width).sum()) for width in (3, 4, 6, 8, 9)}
                values = unique.numel()
                code_bytes = sum(width * group * count // 8 for width, count in ((int(key), count) for key, count in counts.items()))
                header_bytes = 3 * ((len(unique) + 1) // 2)
                descriptors = 9 * len(unique) + 8 if policy in probes else 0
                relative = float(torch.linalg.vector_norm(change) / denominator) if denominator else None
                report['rows'].append({'call': index, 'layer': call['layer'], 'policy': policy, 'tolerance': tolerance,
                    'group': group, 'sampled_history_pixels': len(deduplicated), 'sampled_source_values': values,
                    'cell_width_counts': counts, 'mean_code_bits': sum(int(key) * count for key, count in counts.items()) / len(unique),
                    'estimated_code_bytes': code_bytes, 'estimated_header_bytes': header_bytes,
                    'estimated_descriptor_bytes': descriptors, 'estimated_payload_bytes': code_bytes + header_bytes + descriptors,
                    'reference_output_l2': float(denominator), 'output_error_l2': float(torch.linalg.vector_norm(change)),
                    'output_relative_l2': relative, 'output_maximum_error': float(change.abs().amax()),
                    'controller_cells': len(unique), 'candidate_rounding_values': values * 4,
                    'candidate_norm_reductions': len(unique) * 5,
                    'scalar_square_roots': len(unique) * 5 if norm == 'l2' else 0,
                    'sum_squares_values': values * 5 if norm == 'l2' else 0})
            decision_path = output / f'call-{index:04d}.npz'
            np.savez_compressed(decision_path, **preserved)
            report['decisions'].append({'call': index, 'arrays': str(decision_path.resolve().relative_to(ROOT)),
                                        'arrays_sha256': digest(decision_path)})
            write_json(output / 'report.json', report)
            print(index, call['layer'], len(unique), 'cells screened', flush=True)
    report['status'] = 'complete'
    write_json(output / 'report.json', report)
    write_table(output / 'rows.csv', [{key: value for key, value in row.items() if key != 'cell_width_counts'} for row in report['rows']])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    screen(args.capture, args.output)


if __name__ == '__main__':
    main()
