#!/usr/bin/env python3
"""Screen shared residual moments on the largest native causal-cache layers.

Uses existing weight-only geometry, not a learned/calibrated correction. All
matrix products are offline weight preparation or error-evaluation oracles.
No changed complete network, native moment format or hardware pipeline exists.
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
from cache_residual_moment import encode, principal_basis
from continuation_codec import encode as source_encode, quantize
from probe_cache_precision_proxy import history_cells, restore_history, output_change
from probe_temporal_weight_guard import quantized_weights
from report_winograd import write_table


SOURCES = ('probe_cache_residual_moments.py', 'cache_residual_moment.py', 'activation_rounding.py',
           'continuation_codec.py', 'range_class_headers.py', 'winograd_input_encoding.py',
           'probe_cache_precision_proxy.py', 'probe_temporal_weight_guard.py', 'activation_pilot.py')


def receiving_weights(weight):
    outputs, channels = weight.shape[:2]
    temporal = weight.float().permute(2, 3, 4, 1, 0).reshape(3, 9 * channels, outputs)
    codes, exponents = quantized_weights(temporal, 7)
    actual = torch.ldexp(codes.float().reshape(3, -1, 256, outputs), exponents[None, :, None])
    actual = actual.reshape(3, -1, outputs)[:, :9*channels]
    kernel = actual.reshape(3, 3, 3, channels, outputs).permute(4, 3, 0, 1, 2)
    pixel_weights = kernel[:, :, :2].permute(1, 2, 3, 4, 0).flatten(1)
    return kernel, pixel_weights


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--layers', type=int, default=3, help='largest cache layers first;0 selects all')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.layers < 0:
        parser.error('nonnegative layer limit required')
    torch.set_num_threads(4)
    capture_path = args.capture / 'report.json'
    capture = json.loads(capture_path.read_text())
    if capture['status'] != 'complete' or not capture['capture_matches_native']:
        raise ValueError('unchanged complete native video capture required')
    checkpoint = capture['checkpoint']
    weight_path = Path(hf_hub_download(checkpoint['repository'], 'vae/diffusion_pytorch_model.safetensors',
                                     revision=checkpoint['revision'], local_files_only=True))
    if digest(weight_path) != checkpoint['files_sha256']['vae/diffusion_pytorch_model.safetensors']:
        raise ValueError('pinned receiving weights differ')
    available = {}
    for index, call in enumerate(capture['calls']):
        if 'arrays' in call and call['layer'].endswith(('.conv1', '.conv2')):
            available.setdefault(call['layer'], (index, call))
    ordered = sorted(available, key=lambda name: (-int(np.prod(available[name][1]['input_shape'][1:2] + available[name][1]['input_shape'][3:])), name))
    selected = ordered[:args.layers] if args.layers else ordered
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 1, 'kind': 'shared-cache-residual-moment-screen', 'status': 'running',
              'experiments': revision(ROOT), 'torch': torch.__version__, 'device': 'cpu',
              'capture_sha256': digest(capture_path), 'checkpoint': checkpoint,
              'settings': {'source_bits': 4, 'moment_bits': 8, 'weight_bits': 7, 'group_maximum': 128,
                           'layer_limit': args.layers, 'selection': 'largest C*H*W per persistent frame; alphabetical tie break',
                           'layers': selected, 'moment_basis_preparation': 'weights only, summed over two future temporal taps and all spatial positions/outputs'},
              'source_sha256': {name: digest(ROOT/'scripts'/name) for name in SOURCES},
              'rows': [], 'uniform_baselines': [], 'evidence': [], 'limitations': [
                  'Low-rank residual correction, mean correction and receiving geometry are existing principles',
                  'Only selected native samples are evaluated; no changed full-network trajectory or task result',
                  'Weights match direct tap-major W7 preparation, but local FP64 errors exclude final A8 receiving rounding and nonlinear suffixes',
                  'Moments are quantized INT8 containers; a packed source+moment format and output epilogue are not implemented',
                  'Proposed basis/coefficient capacities and scalar/vector operation counts are not measured hardware costs',
                  'Scalar-times128 correction must satisfy actual vector throughput, SRAM ports and output cadence',
                  'No activation calibration enters weight-only bases; no target energy, cycle or novelty claim']}
    target = args.output/'report.json'
    with safe_open(weight_path, framework='pt', device='cpu') as archive:
        for name in selected:
            index, call = available[name]
            source_path = args.capture / call['arrays']
            if digest(source_path) != call['arrays_sha256']:
                raise ValueError('native source sample differs')
            with np.load(source_path, allow_pickle=False) as data:
                source = torch.from_numpy(data['source'][0].copy()).bfloat16()
            weight = archive.get_tensor(f'decoder.{name}.weight').bfloat16()
            kernel, pixel_weights = receiving_weights(weight)
            group = gcd(128, weight.shape[1])
            basis, eigenvalues = principal_basis(pixel_weights, group=group, rank=4)
            cells = history_cells(source, group)
            original = cells.reshape(-1, basis.shape[0], group)
            encoded_source = source_encode(cells, group=group)
            codes, exponents = quantize(encoded_source, 4, block=group)
            exponents = exponents.reshape(original.shape[:2])
            base = torch.ldexp(codes.double().reshape_as(original), exponents[..., None])
            baseline = output_change(source, restore_history(base.reshape_as(cells), source.shape[1], weight.shape[1]), kernel)
            base_energy = baseline.square().sum()
            ones = torch.ones(basis.shape[0], group, 1, dtype=torch.float64) / group**.5
            sign = torch.where(basis[:, :, :1] >= 0, torch.ones_like(basis[:, :, :1]), -torch.ones_like(basis[:, :, :1])) / group**.5
            variants = [('ones', ones), ('weight-sign', sign), ('principal1', basis[:, :, :1]),
                        ('principal2', basis[:, :, :2]), ('principal4', basis)]
            preserved = {'weight_eigenvalues': eigenvalues.numpy(), 'principal_basis': basis.numpy(),
                         'source4_codes': codes.numpy(), 'source4_exponents': exponents.numpy(),
                         'baseline_output_error': baseline.numpy()}
            trace = eigenvalues.sum(-1)
            for uniform_bits in (4, 5, 6, 8):
                uniform_codes, uniform_exponents = quantize(encoded_source, uniform_bits, block=group)
                uniform_values = torch.ldexp(uniform_codes.double(), uniform_exponents)
                uniform_change = output_change(source, restore_history(uniform_values, source.shape[1], weight.shape[1]), kernel)
                report['uniform_baselines'].append({'layer': name, 'call': index, 'bits': uniform_bits, 'group': group,
                    'code_header_bits_per_value': uniform_bits + 12/group,
                    'output_error_l2': float(uniform_change.square().sum().sqrt())})
                preserved[f'uniform{uniform_bits}-output-error'] = uniform_change.numpy()
            for label, directions in variants:
                moments = encode(original, base, exponents, directions, bits=8)
                approximate = restore_history(moments.reconstructed.reshape_as(cells), source.shape[1], weight.shape[1])
                change = output_change(source, approximate, kernel)
                ratio = float(change.square().sum() / base_energy) if base_energy else 0.
                rank = directions.shape[-1]
                report['rows'].append({'layer': name, 'call': index, 'basis': label, 'rank': rank, 'group': group,
                    'baseline_output_error_l2': float(base_energy.sqrt()), 'corrected_output_error_l2': float(change.square().sum().sqrt()),
                    'receiving_error_energy_ratio': ratio,
                    'source_error_energy_ratio': float((moments.reconstructed-original.double()).square().sum() / (base-original.double()).square().sum()),
                    'mean_top1_weight_energy': float((eigenvalues[:, -1] / trace).mean()),
                    'mean_top4_weight_energy': float((eigenvalues[:, -4:].sum(-1) / trace).mean()),
                    'proposed_code_moment_header_bits_per_value': 4 + 8*rank/group + 12/group,
                    'basis_fp32_capacity_bytes': directions.numel()*4,
                    'output_coefficients_fp32_capacity_bytes': basis.shape[0]*2*9*weight.shape[0]*rank*4,
                    'projection_scalar_multiplies_per_cell': group*rank,
                    'correction_vector_fmas_per_pair_per_spatial_row': 27*basis.shape[0]*weight.shape[0]*rank})
                preserved[label+'-moment-codes'] = moments.codes.numpy()
                preserved[label+'-moment-exponents'] = moments.exponents.numpy()
                preserved[label+'-output-error'] = change.numpy()
            evidence = args.output/f'layer-{index:04d}.npz'
            np.savez_compressed(evidence, **preserved)
            report['evidence'].append({'layer': name, 'arrays': str(evidence.resolve().relative_to(ROOT)), 'arrays_sha256': digest(evidence)})
            write_json(target, report)
            print(name, [(row['basis'],round(row['receiving_error_energy_ratio'],5)) for row in report['rows'] if row['layer']==name], flush=True)
    report['status']='complete'
    write_json(target, report)
    write_table(args.output/'rows.csv', report['rows'])


if __name__ == '__main__':
    main()
