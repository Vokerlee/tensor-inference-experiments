#!/usr/bin/env python3
"""Screen both spatial axes on cached real weights and native meta geometry.

The full-F2 and five-product columns assume generic nonzero transformed
vectors and universally legal activations after the prepared weight guard.
They are not strict lower bounds when input zeros or equality permit reuse.
No activation, complete output, cycle or energy result is measured here.
"""

import argparse
import json
from math import ceil
from pathlib import Path

import torch

from activation_pilot import ROOT, digest, revision, write_json
from modern_models import SANA, provenance, snapshot
from profile_generative_decoders import inventory
from report_winograd import write_table
from temporal_convolution import prepare_planes


@torch.inference_mode()
def main():
    from diffusers import AutoencoderDC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latent-size', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.latent_size < 1:
        parser.error('positive latent spatial size required')
    torch.set_num_threads(4)
    directory = snapshot(*SANA)
    config = json.loads((directory / 'vae/config.json').read_text())
    with torch.device('meta'):
        meta = AutoencoderDC.from_config(config).eval().requires_grad_(False).to(torch.bfloat16)
        latent = torch.empty(1, config['latent_channels'], args.latent_size, args.latent_size, dtype=torch.bfloat16)
        geometry = inventory(meta, lambda: meta.decode(latent, return_dict=False)[0])
    model = AutoencoderDC.from_pretrained(directory, subfolder='vae', torch_dtype=torch.bfloat16)
    model.eval().requires_grad_(False)
    modules = dict(model.named_modules())
    rows = []
    for call in geometry['convolution_calls']:
        layer = modules[call['name']]
        if (not isinstance(layer, torch.nn.Conv2d) or layer.kernel_size != (3, 3)
                or layer.stride != (1, 1) or layer.dilation != (1, 1) or layer.groups != 1
                or layer.in_channels % 32):
            continue
        batch, outputs, height, width = call['output_shape']
        channels = layer.in_channels
        for axis, axes in [('vertical', (2, 3, 1, 0)), ('horizontal', (3, 2, 1, 0))]:
            pairs = batch * ((height // 2) * width if axis == 'vertical' else (width // 2) * height)
            singletons = batch * ((height % 2) * width if axis == 'vertical' else (width % 2) * height)
            planes = layer.weight.float().permute(axes).reshape(3, -1, outputs)
            for bits in (8, 7, 6):
                full = prepare_planes(planes, channels=channels, bits=bits, algorithm='full-f2')
                five = prepare_planes(planes, channels=channels, bits=bits, algorithm='two-tap')
                full_eligible = sum(int(window.eligible.sum()) for window in full.windows)
                five_eligible = sum(int(window.eligible.sum()) for window in five.windows)
                groups = sum(window.eligible.numel() for window in full.windows)
                direct = (6 * pairs + 3 * singletons) * groups
                rows.append({'layer': call['name'], 'axis': axis, 'weight_bits': bits,
                             'input_channels': channels, 'outputs': outputs, 'height': height, 'width': width,
                             'macs': call['macs'], 'weight_k_n_groups': groups,
                             'full_eligible_k_n': full_eligible, 'five_eligible_k_n': five_eligible,
                             'unsplit_im2col_geometric_vectors': batch * height * width * ceil(9 * channels / 256) * ceil(outputs / 128),
                             'axis_direct_geometric_vectors': direct,
                             'full_f2_generic_ideal_vectors': direct - 2 * pairs * full_eligible,
                             'five_generic_ideal_vectors': direct - pairs * five_eligible})
                print(call['name'], axis, bits, full_eligible, five_eligible, groups, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / 'weights.csv', rows)
    weight_file = directory / 'vae/diffusion_pytorch_model.safetensors'
    write_json(args.output / 'report.json', {
        'schema': 1, 'kind': 'sana-both-axis-prepared-weight-screen', 'status': 'complete',
        'experiments': revision(ROOT), 'torch': torch.__version__, 'device': 'cpu/meta',
        'checkpoint': provenance(*SANA, directory), 'weights_sha256': digest(weight_file),
        'latent_shape': [1, config['latent_channels'], args.latent_size, args.latent_size],
        'geometry': geometry, 'rows': rows,
        'source_sha256': {name: digest(ROOT / 'scripts' / name) for name in (
            'probe_sana_axis_weights.py', 'profile_generative_decoders.py', 'temporal_convolution.py',
            'probe_temporal_weight_guard.py', 'exact_temporal_winograd.py', 'two_tap_temporal.py',
            'winograd_input_encoding.py', 'modern_models.py')},
        'limitations': [
            'Static real-weight eligibility only; activation guards and quality have not been evaluated',
            'Generic dense ideal assumes legal nonzero source transforms; zeros/equality can reduce work further',
            'Both orientations measured; horizontal eligibility cannot be reused as a vertical result',
            'Unsplit physical K grouping changes quantization; matched numerical comparison still required',
            'No setup, transform, output, bank, energy or chip-time result',
        ],
    })


if __name__ == '__main__':
    main()
