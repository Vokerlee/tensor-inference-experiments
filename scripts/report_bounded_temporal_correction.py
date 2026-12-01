#!/usr/bin/env python3
"""Rebuild correction masks and witnesses from immutable native captures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bounded_correction_audit import check_mask, check_witness, encoded_source, encoded_weights, masks, statistics
from report_headroom_temporal import verify_source
from report_source_codec import load_archives
from report_winograd import write_table


def checked_arrays(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('correction/capture attachment fingerprint changed')
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def audit(report, capture, source_arrays, mask_arrays, witness_arrays, load_weight):
    """Independent numerical audit; source and archive integrity are checked by generate."""
    config = report['settings']
    if (config['K'] != 256 or config['N'] != 128 or config['weight_bits'] != 7
            or config['activation_bits'] != 8 or config['capacity_guard'] is not True
            or report['checkpoint'] != capture['checkpoint']):
        raise ValueError('unsupported correction/capture contract')
    rows = {}
    for row in report['rows']:
        key = (row['layer'], row['order'], row['call'], row['pair'], row['cap'])
        if key in rows:
            raise ValueError('duplicate correction statistics row')
        rows[key] = row
    stored = {(item['layer'], item['order']): mask_arrays(item) for item in report['masks']}
    if len(stored) != len(report['masks']):
        raise ValueError('duplicate correction mask attachment')
    witnesses = {}
    for item in report['witnesses']:
        key = (item['layer'], item['order'], item['call'], item['pair'], item['cap'])
        witnesses.setdefault(key, []).append(item)
    used_rows, used_masks, used_witnesses, summary = set(), set(), 0, []
    layers = list(dict.fromkeys(call['layer'] for call in capture['calls'] if 'arrays' in call))
    for layer in layers:
        weight = load_weight(layer)
        for order in config['orders']:
            kernel, scale = encoded_weights(weight, order)
            columns = (kernel.shape[-1] + 127) // 128
            all_masks = stored[layer, order]
            for index, call in enumerate(capture['calls']):
                if call['layer'] != layer or 'arrays' not in call:
                    continue
                samples = source_arrays(call)['source']
                for pair, values in enumerate(samples):
                    codes, exponent = encoded_source(values, weight.shape[1], order)
                    for cap in config['caps']:
                        payloads = [masks(codes, exponent, kernel[:, :, col * 128:(col + 1) * 128], cap)
                                    for col in range(columns)]
                        payload = {name: np.stack([item[name] for item in payloads], axis=-1)
                                   for name in ('selected', 'candidate', 'baseline')}
                        payload.update({name: payloads[0][name] for name in ('exceptions', 'sparse-work')})
                        prefix = f'call{index}-pair{pair}-cap{cap}'
                        for name, value in payload.items():
                            key = f'{prefix}-{name}'
                            check_mask(all_masks[key], value)
                            used_masks.add((layer, order, key))
                        key = (layer, order, index, pair, cap)
                        row, calculated = rows[key], statistics(payload)
                        if any(row[name] != value for name, value in calculated.items()):
                            raise ValueError('correction statistics disagree with reconstructed masks')
                        used_rows.add(key)
                        summary.append({**dict(zip(('layer', 'order', 'call', 'pair', 'cap'), key)), **calculated})
                        for item in witnesses.get(key, []):
                            proof = witness_arrays(item)
                            r, g, n = item['row'], item['group'], item['column']
                            if not payload['selected'][r, g, n]:
                                raise ValueError('witness is not a selected correction row')
                            expected = {'source_codes': codes[:, r:r + 1, g * 256:(g + 1) * 256],
                                        'source_exponents': exponent[:, r:r + 1, g:g + 1],
                                        'weight_codes': kernel[:, g * 256:(g + 1) * 256, n * 128:(n + 1) * 128],
                                        'weight_exponents': scale[g:g + 1, n * 128:(n + 1) * 128]}
                            for name, value in expected.items():
                                check_mask(proof[name], value)
                            check_witness(proof)
                            if item.get('direct_bit_identical') is not True or item.get('integer_bit_identical') is not True:
                                raise ValueError('invalid correction witness declaration')
                            used_witnesses += 1
    if (used_rows != rows.keys() or used_witnesses != len(report['witnesses'])
            or len(used_masks) != sum(len(value) for value in stored.values())):
        raise ValueError('unmatched correction rows, masks or witnesses')
    return summary, used_witnesses


def generate(archive, capture_archive, output):
    current, _, _ = load_archives([archive])
    all_reports, attachments, provenance = load_archives([archive, capture_archive])
    captures = [(name, entry, report) for name, entry, report in all_reports
                if report['kind'] == 'wan-real-video-causal-capture']
    if len(current) != 1 or len(captures) != 1:
        raise ValueError('one correction report and one native capture required')
    _, _, report = current[0]
    capture_name, capture_entry, capture = captures[0]
    root = Path(__file__).resolve().parents[1]
    verify_source(report, root)
    verify_source(capture, root)
    if (report['kind'] != 'bounded-temporal-correction-source-screen'
            or report['capture_sha256'] != capture_entry['source_sha256']
            or not capture['capture_matches_native']):
        raise ValueError('unmatched native correction capture')
    # Checkpoint access only extracts fixed weights; quantization and decisions
    # are rebuilt independently in NumPy. No checkpoint is downloaded.
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    checkpoint = report['checkpoint']
    filename = 'vae/diffusion_pytorch_model.safetensors'
    path = Path(hf_hub_download(checkpoint['repository'], filename,
                               revision=checkpoint['revision'], local_files_only=True))
    if hashlib.sha256(path.read_bytes()).hexdigest() != checkpoint['files_sha256'][filename]:
        raise ValueError('checkpoint fingerprint changed')
    def attachment(item, sha, *, capture_relative=False):
        logical = f"{capture_name}/{item['arrays']}" if capture_relative else item['arrays'].removeprefix('results/')
        return checked_arrays(attachments[logical], item[sha])
    with safe_open(path, framework='pt', device='cpu') as weights:
        rows, witnesses = audit(report, capture, lambda item: attachment(item, 'arrays_sha256', capture_relative=True),
                                lambda item: attachment(item, 'sha256'), lambda item: attachment(item, 'sha256'),
                                lambda layer: weights.get_tensor(f'decoder.{layer}.weight').float().numpy())
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / 'rows.csv', rows)
    summary = {'schema': 1, 'source_commit': report['experiments']['commit'],
               'reconstructed_rows': len(rows), 'exact_integer_witnesses': witnesses,
               'archive_provenance': provenance, 'limitations': [
                   'Native activation samples, not changed full-model trajectories or population estimates',
                   'NumPy reconstructs quantization, complete masks, counters and INT64 proof outputs independently',
                   'Capacity guard excludes extra cold-weight planes, controller and physical SRAM costs',
                   'Scalar-vector corrections are not extra deployment GEMMs; proof GEMMs are offline checks',
                   'No target-chip energy, latency or established novelty follows from this audit']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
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
