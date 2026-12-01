#!/usr/bin/env python3
"""Locate convolution-exclusive producer values in pinned decoder graphs."""

import argparse
import inspect
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import torch

from activation_pilot import ENGINE, ROOT, digest, revision, write_json
from meta_source_consumers import trace
from profile_generative_decoders import MODELS


@torch.inference_mode()
def main():
    import diffusers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--latent-shape', type=int, nargs='+')
    parser.add_argument('--geometry-reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    name, repository, checkpoint, default_shape, conditioned = MODELS[args.model]
    shape = tuple(args.latent_shape or default_shape)
    if len(shape) != len(default_shape) or min(shape) < 1 or shape[1] != default_shape[1]:
        parser.error('positive latent shape with the pinned channel contract required')
    if args.output.exists():
        parser.error('choose a new output file')
    configuration = Path(hf_hub_download(repository, 'vae/config.json', revision=checkpoint, local_files_only=True))
    factory = getattr(diffusers, name)
    implementation = Path(inspect.getfile(factory))
    experiments, engine = revision(ROOT), revision(ENGINE)
    if experiments['dirty']:
        raise ValueError('commit source changes before profiling')
    with torch.device('meta'):
        model = factory.from_config(json.loads(configuration.read_text())).eval().requires_grad_(False).to(dtype=torch.bfloat16)
        values = torch.empty(shape, dtype=torch.bfloat16)
        options = {'temb': torch.zeros(shape[0])} if conditioned else {}
        result = trace(model, lambda: model.decode(values, return_dict=False, **options)[0])
    reference = None
    if args.geometry_reference:
        original = json.loads(args.geometry_reference.read_text())
        actual = [(row['name'], row['input']['shape'], row['output'][0]['shape']) for row in result['calls']]
        expected = [(row['name'], row['input_shape'], row['output_shape']) for row in original['geometry']['convolution_calls']]
        if (original['model'] != args.model or original['latent_shape'] != list(shape)
                or original['checkpoint']['revision'] != checkpoint
                or original['checkpoint']['config_sha256'] != digest(configuration) or actual != expected):
            raise ValueError('convolution graph differs from independent geometry reference')
        reference = {'sha256': digest(args.geometry_reference), 'all_convolution_calls_match': True}
    if revision(ROOT) != experiments or revision(ENGINE) != engine:
        raise ValueError('source changed during trace')
    record = {'schema': 1, 'kind': 'decoder-source-consumer-profile', 'status': 'complete',
              'model': args.model, 'scope': 'complete decoder, shape-only logical storage uses',
              'experiments': experiments, 'engine': engine, 'latent_shape': list(shape),
              'checkpoint': {'repository': repository, 'revision': checkpoint,
                             'config_sha256': digest(configuration), 'weights_loaded': False},
              'torch': torch.__version__, 'diffusers': diffusers.__version__,
              'installed_vae_source_sha256': digest(implementation), 'geometry_reference': reference,
              'source_sha256': {filename: digest(ROOT / 'scripts' / filename) for filename in (
                  'profile_decoder_source_consumers.py', 'meta_source_consumers.py',
                  'profile_generative_decoders.py', 'activation_pilot.py')},
              **result, 'limitations': [
                  'Logical ATen storage uses, not compiler fusion, physical traffic, residency, latency or energy',
                  'Storage aliases are conservative; disjoint views still share one backing allocation',
                  'All non-view consumers outside candidate convolution modules are treated as raw requirements',
                  'Mutable uses and graph outputs prevent an exclusive-producer classification',
                  'Exclusive producer storage is an optimization opportunity, not an implemented encoded-only graph',
                  'Whole-cell source layout, dynamic consumer precision and bank/metadata ports still need validation',
                  'Shape-only graphs contain no activation distributions or task-quality evidence',
              ]}
    write_json(args.output, record)
    print(json.dumps({key: value for key, value in result['summary'].items() if key != 'sources'}), flush=True)


if __name__ == '__main__':
    main()
