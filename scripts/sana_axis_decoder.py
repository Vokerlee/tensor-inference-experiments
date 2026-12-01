#!/usr/bin/env python3
"""Replay complete captured SANA outputs with guarded vertical-axis convolutions."""

import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path

import numpy as np
import torch

from activation_pilot import ENGINE, ROOT, digest, revision
from decoder_trial import run
from modern_models import SANA, provenance, snapshot
from spatial_axis_convolution import convolution, prepare
from winograd_decoder_pilot import eligible
from winograd_streaming import use_product_backend


POLICIES = {
    'factored-auto': ('factored', 8, False),
    'factored-direct': ('factored', 8, True),
    'five-auto': ('two-tap', 8, False),
    'five-direct': ('two-tap', 8, True),
    'hybrid-auto8': ('hybrid', 8, False),
    'hybrid-auto7': ('hybrid', 7, False),
    'hybrid-auto6': ('hybrid', 6, False),
    'four-auto7': ('full-f2', 7, False),
    'four-auto6': ('full-f2', 6, False),
}


@contextmanager
def modified(layers, policy, record, *, weight_bits, tile_batch, five_setup_budget_vectors=0,
             weight_format="pot", weight_limit=None):
    algorithm, minimum, direct = POLICIES[policy]
    originals = {name: layer.forward for name, layer in layers.items()}
    prepared = {name: prepare(layer.weight, bits=weight_bits, algorithm=algorithm,
                              weight_format=weight_format, weight_limit=weight_limit)
                for name, layer in layers.items()}
    record['weight_preparation'] = []
    for name, weights in prepared.items():
        item = {'layer': name, 'algorithm': algorithm, 'weight_bits': weight_bits,
                'windows': len(weights.windows), 'padded_K': weights.windows[0].codes.shape[1],
                'stored_weight_bytes': 0, 'full_eligible_k_n_groups': 0, 'five_eligible_k_n_groups': 0,
                'weight_scale_format': weight_format, 'weight_code_limit': weight_limit,
                'post_block_weight_scale_bytes': 0}
        for window in weights.windows:
            item['stored_weight_bytes'] += window.codes.numel() + window.exponents.numel() * 4
            if algorithm in ('full-f2', 'hybrid', 'factored'):
                full = window if algorithm == 'full-f2' else window.full
                item['stored_weight_bytes'] += full.transformed.numel()
                item['full_eligible_k_n_groups'] += int(full.eligible.sum())
            if algorithm in ('two-tap', 'hybrid', 'factored'):
                five = window if algorithm == 'two-tap' else window.five
                item['stored_weight_bytes'] += five.shared.numel()
                item['five_eligible_k_n_groups'] += int(five.eligible.sum())
        if weights.post_scales is not None:
            item['post_block_weight_scale_bytes'] = sum(scale.numel() * scale.element_size() for scale in weights.post_scales)
            item['stored_weight_bytes'] += item['post_block_weight_scale_bytes']
        record['weight_preparation'].append(item)

    def replacement(name, layer):
        def forward(values):
            output, stats = convolution(values, prepared[name], layer.bias, padding=layer.padding[0],
                                        tile_batch=tile_batch, minimum_bits=minimum, force_direct=direct,
                                        five_setup_budget_vectors=five_setup_budget_vectors)
            record['calls'].append({'layer': name, 'input_shape': list(values.shape),
                                    'output_shape': list(output.shape), **stats})
            if len(record['calls']) % 5 == 0:
                print(policy, len(record['calls']), 'convolutions', flush=True)
            return output
        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = originals[name]


@torch.inference_mode()
def main():
    from diffusers import AutoencoderDC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--tile-batch', type=int, default=1024)
    parser.add_argument('--weight-bits', type=int, choices=(6, 7, 8), default=7)
    parser.add_argument('--weight-scale-format', choices=('pot', 'dyadic3', 'linear'), default='pot')
    parser.add_argument('--weight-code-limit', type=int, choices=(42, 63, 127))
    parser.add_argument('--product-backend', choices=('torch', 'engine'), default='torch')
    parser.add_argument('--product-library', type=Path)
    parser.add_argument('--five-setup-budget-vectors', type=int, default=0,
                        help='nonnegative saved-vector setup hint for fixed-precision five-product cases')
    parser.add_argument('--minimum-channels', type=int, default=0,
                        help='explicit shape-only inclusion control; all eligible layers by default')
    parser.add_argument('--minimum-outputs', type=int, default=0,
                        help='match prior decoder studies by retaining narrow output layers in native arithmetic')
    parser.add_argument('--case', action='append', choices=tuple(POLICIES), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.product_library is not None and args.product_backend != 'engine':
        parser.error('--product-library requires --product-backend engine')
    if (args.count < 1 or args.tile_batch < 1 or min(args.minimum_channels, args.minimum_outputs) < 0
            or len(set(args.case)) != len(args.case)):
        parser.error('positive count/tile size, nonnegative inclusion bound and unique cases required')
    if args.five_setup_budget_vectors < 0 or (args.five_setup_budget_vectors
            and any(POLICIES[case][0] != 'two-tap' for case in args.case)):
        parser.error('setup budgets require only five-auto/five-direct cases')
    if ((args.weight_scale_format != 'pot' or args.weight_code_limit is not None)
            and any(POLICIES[case][0] not in ('two-tap', 'factored') for case in args.case)):
        parser.error('common weight-scale controls require fixed five/factored cases')
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    source = args.inputs / 'inputs.npz'
    manifest = json.loads((args.inputs / 'inputs.json').read_text())
    if manifest['status'] != 'complete' or digest(source) != manifest['arrays_sha256']:
        raise ValueError('incomplete or modified captured inputs')
    with np.load(source, allow_pickle=False) as arrays:
        inputs = arrays['inputs'][:args.count].copy()
        reference = arrays['raw'][:args.count].copy()
    if len(inputs) != args.count:
        raise ValueError('more inputs requested than captured')
    directory = snapshot(*SANA)
    model = AutoencoderDC.from_pretrained(directory, subfolder='vae', torch_dtype=torch.bfloat16)
    model.eval().requires_grad_(False).to('cuda')
    layers = {name: layer for name, layer in eligible(model.decoder).items()
              if layer.in_channels >= args.minimum_channels and layer.out_channels >= args.minimum_outputs}
    native = ENGINE / 'build/libtensor_inference_engine_torch.so'
    report = {
        'schema': 1, 'kind': 'sana-guarded-spatial-axis-decoder', 'model': 'dc-ae-sana-decoder',
        'experiments': revision(ROOT), 'engine': revision(ENGINE), 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(), 'checkpoint': provenance(*SANA, directory),
        'inputs': manifest, 'input_sha256': digest(source),
        'settings': {'count': args.count, 'tile_batch': args.tile_batch, 'weight_bits': args.weight_bits,
                     'minimum_channels': args.minimum_channels, 'cases': args.case, 'K': 256, 'N': 128,
                     'weight_scale_format': args.weight_scale_format, 'weight_code_limit': args.weight_code_limit},
        'eligible_layers': list(layers), 'native_sha256': digest(native),
        'source_sha256': {name: digest(ROOT / 'scripts' / name) for name in (
            'sana_axis_decoder.py', 'spatial_axis_convolution.py', 'decoder_trial.py',
            'temporal_convolution.py', 'hybrid_temporal.py', 'headroom_temporal.py', 'two_tap_temporal.py',
            'zero_aware_temporal.py', 'exact_temporal_winograd.py', 'factored_temporal.py', 'temporal_source_screen.py',
            'probe_temporal_weight_guard.py', 'winograd_input_encoding.py', 'winograd_streaming.py',
            'sana_decoder_feedback.py', 'modern_models.py', 'activation_pilot.py', 'winograd_decoder_pilot.py',
            'common_weight_scale.py', 'block_scale_formats.py')},
        'limitations': [
            'Known one-axis filtering algebra; no novelty claim for Winograd or five-product identity alone',
            'Historical/default products use torch.bmm; own-engine GEMM requires explicit product-backend selection',
            'Current overlapping source windows are independently quantized; there is no encoded producer cache',
            'Source layout conversion, transforms, guard scans, compaction, extra weights and output routing have costs',
            'Proposed INT8 K256/N128 differs from native FP8; narrow codes still occupy INT8 containers',
            'Matched axis-direct quantization differs from unsplit im2col K groups; geometry and fidelity baselines are separate',
            'Unsplit geometric im2col capacity does not elide known padding or exploit structural reuse',
            'Pixel reconstruction fidelity is not a perceptual/semantic task or population quality metric',
            'Input states come from captured native two-step SANA-Sprint generation, not independent new generation',
            'CUDA oracle runtime and memory allocation are not target-chip cycles or energy',
        ],
    }
    report['settings']['five_setup_budget_vectors'] = args.five_setup_budget_vectors
    report['settings']['minimum_outputs'] = args.minimum_outputs
    report['settings']['product_backend'] = args.product_backend
    if args.product_backend == 'engine':
        report['product_library_sha256'] = digest(args.product_library or native)

    def decode(values):
        tensor = torch.from_numpy(values).to('cuda', torch.bfloat16)
        return model.decode(tensor, return_dict=False)[0].float().cpu().numpy()

    contexts = {'original': lambda record: nullcontext()}
    for policy in args.case:
        contexts[policy] = lambda record, policy=policy: modified(
            layers, policy, record, weight_bits=args.weight_bits, tile_batch=args.tile_batch,
            five_setup_budget_vectors=args.five_setup_budget_vectors,
            weight_format=args.weight_scale_format, weight_limit=args.weight_code_limit)
    with use_product_backend(args.product_backend, args.product_library):
        run(args.output, report, inputs, reference, decode, contexts)


if __name__ == '__main__':
    main()
