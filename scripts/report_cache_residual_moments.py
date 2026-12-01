#!/usr/bin/env python3
"""Audit archived shared cache moments against native inputs and W7 weights."""

import argparse
import hashlib
import json
from math import gcd
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open

from cache_moment_numpy_audit import audit_call
from report_headroom_temporal import verify_source
from report_source_codec import load_archives
from report_winograd import write_table


BASES = {'ones', 'weight-sign', 'principal1', 'principal2', 'principal4'}


def comparison_rows(report):
    controls = {(row['layer'], row['bits']): row for row in report.get('uniform_baselines', [])}
    result = []
    for row in report['rows']:
        for bits in (4, 5, 6, 8):
            control = controls.get((row['layer'], bits))
            if control is None:
                continue
            cost = row['proposed_code_moment_header_bits_per_value']
            other_cost = control['code_header_bits_per_value']
            error, other_error = row['corrected_output_error_l2'], control['output_error_l2']
            result.append({'layer': row['layer'], 'basis': row['basis'], 'uniform_bits': bits,
                           'proposed_bits_per_value': cost, 'uniform_bits_per_value': other_cost,
                           'output_error_l2_ratio': error / other_error,
                           'moment_dominates': cost <= other_cost and error <= other_error and (cost < other_cost or error < other_error),
                           'uniform_dominates': cost >= other_cost and error >= other_error and (cost > other_cost or error > other_error)})
    return result


def generate(archive, capture_archive, output):
    documents, attachments, provenance = load_archives([archive, capture_archive])
    campaigns = [entry for entry in documents if entry[2].get('kind') == 'shared-cache-residual-moment-screen']
    captures = [entry for entry in documents if entry[2].get('kind') == 'wan-real-video-causal-capture']
    if len(campaigns) != 1 or len(captures) != 1:
        raise ValueError('one moment screen and one native capture required')
    name, _, report = campaigns[0]
    capture_name, capture_entry, capture = captures[0]
    root = Path(__file__).resolve().parents[1]
    for document in (report, capture):
        verify_source(document, root)
    if (report['capture_sha256'] != capture_entry['source_sha256']
            or report['checkpoint'] != capture['checkpoint']
            or not capture['capture_matches_native']
            or any(report['settings'][key] != value for key, value in (
                ('source_bits', 4), ('moment_bits', 8), ('weight_bits', 7), ('group_maximum', 128)))):
        raise ValueError('matched native capture and declared moment screen required')
    available = {}
    for index, call in enumerate(capture['calls']):
        if 'arrays' in call and call['layer'].endswith(('.conv1', '.conv2')):
            available.setdefault(call['layer'], (index, call))
    ordered = sorted(available, key=lambda layer: (-int(np.prod(available[layer][1]['input_shape'][1:2]
                                                        + available[layer][1]['input_shape'][3:])), layer))
    limit = report['settings']['layer_limit']
    expected = ordered[:limit] if limit else ordered
    if (report['settings']['layers'] != expected
            or [entry['layer'] for entry in report['evidence']] != expected
            or {row['layer'] for row in report['rows']} != set(expected)):
        raise ValueError('complete ordered unique selected-layer evidence required')
    checkpoint = capture['checkpoint']
    weight_path = Path(hf_hub_download(checkpoint['repository'], 'vae/diffusion_pytorch_model.safetensors',
                                     revision=checkpoint['revision'], local_files_only=True))
    if hashlib.sha256(weight_path.read_bytes()).hexdigest() != checkpoint['files_sha256']['vae/diffusion_pytorch_model.safetensors']:
        raise ValueError('pinned model weights changed')
    has_uniform = bool(report.get('uniform_baselines'))
    if has_uniform and len(report['uniform_baselines']) != 4 * len(expected):
        raise ValueError('four matched uniform baselines per layer required')
    audits = []
    with safe_open(weight_path, framework='pt', device='cpu') as weights:
        for evidence in report['evidence']:
            layer = evidence['layer']
            index, call = available[layer]
            rows = [row for row in report['rows'] if row['layer'] == layer]
            uniform = [row for row in report.get('uniform_baselines', []) if row['layer'] == layer]
            if (len(rows) != 5 or {row['basis'] for row in rows} != BASES
                    or any(row['call'] != index or row['group'] != gcd(128, call['input_shape'][1]) for row in rows)
                    or (has_uniform and (len(uniform) != 4 or {row['bits'] for row in uniform} != {4, 5, 6, 8}
                        or any(row['call'] != index or row['group'] != rows[0]['group'] for row in uniform)))):
                raise ValueError('five unique moment variants and matched uniform controls required')
            source_path = attachments[f'{capture_name}/{call["arrays"]}']
            arrays_path = attachments[evidence['arrays'].removeprefix('results/')]
            for path, digest in ((source_path, call['arrays_sha256']), (arrays_path, evidence['arrays_sha256'])):
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError('native source or moment arrays changed')
            with np.load(source_path, allow_pickle=False) as sample, np.load(arrays_path, allow_pickle=False) as arrays:
                keys = {'weight_eigenvalues', 'principal_basis', 'source4_codes', 'source4_exponents', 'baseline_output_error'}
                keys |= {f'{basis}-{field}' for basis in BASES for field in ('moment-codes', 'moment-exponents', 'output-error')}
                keys |= {f'uniform{row["bits"]}-output-error' for row in uniform}
                if set(arrays.files) != keys:
                    raise ValueError('complete unique moment and output-error arrays required')
                weight = weights.get_tensor(f'decoder.{layer}.weight').bfloat16().float().numpy().astype(np.float64)
                audits.append(audit_call(call, sample, weight, rows, arrays, uniform))
    output.mkdir(parents=True, exist_ok=False)
    comparisons = comparison_rows(report)
    write_table(output/'layers.csv', audits)
    if comparisons:
        write_table(output/'uniform-comparisons.csv', comparisons)
    summary = {'schema': 1, 'campaign': name, 'layer_audits': audits,
               'checked_moment_cases': sum(row['variants'] for row in audits),
               'checked_uniform_cases': sum(row['uniform_baselines'] for row in audits),
               'uniform_comparisons': comparisons, 'archive_provenance': provenance,
               'limitations': [
                   'Independent NumPy original-value rounding, W7 physical grouping, moment codes and local output errors',
                   'Prepared principal spaces checked through Gram spectra, orthogonality and invariant subspaces, independent of eigenvector signs',
                   'Only18 native layers have paired sample arrays; this is not all28 persistent-cache layers',
                   'Rates include proposed source bits, moments and class12 headers, not coefficient bandwidth or native format padding',
                   'Offline FP64 local error excludes final A8 receiving rounding and nonlinear full-network suffixes',
                   'No native moment payload, target timing, energy, task-quality or novelty claim']}
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({key: summary[key] for key in ('campaign', 'checked_moment_cases', 'checked_uniform_cases')}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--capture-archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.capture_archive, args.output)


if __name__ == '__main__':
    main()
