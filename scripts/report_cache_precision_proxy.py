#!/usr/bin/env python3
"""Reconstruct all sampled cache-proxy decisions and local errors with NumPy."""

import argparse
import hashlib
import json
from math import gcd
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open

from cache_proxy_numpy_audit import audit_call
from report_headroom_temporal import verify_source
from report_source_codec import load_archives
from report_winograd import write_table


def policy_rows(records):
    groups = {}
    for row in records:
        groups.setdefault((row['policy'], row['tolerance']), []).append(row)
    controls = {row['call']: row for row in groups[('uniform6', None)]}
    result = []
    for (policy, tolerance), rows in groups.items():
        dominates = dominated = 0
        for row in rows:
            baseline = controls[row['call']]
            cost, error = row['estimated_payload_bytes'], row['output_relative_l2']
            other_cost, other_error = baseline['estimated_payload_bytes'], baseline['output_relative_l2']
            dominates += cost <= other_cost and error <= other_error and (cost < other_cost or error < other_error)
            dominated += cost >= other_cost and error >= other_error and (cost > other_cost or error > other_error)
        errors = [row['output_relative_l2'] for row in rows]
        values = sum(row['sampled_source_values'] for row in rows)
        size = sum(row['estimated_payload_bytes'] for row in rows)
        result.append({'policy': policy, 'tolerance': tolerance, 'calls': len(rows),
                       'effective_bits_with_estimated_descriptors': size * 8 / values,
                       'median_local_relative_l2': float(np.median(errors)),
                       'p90_local_relative_l2': float(np.quantile(errors, .9)),
                       'maximum_local_relative_l2': max(errors),
                       'calls_dominating_uniform6': dominates, 'calls_dominated_by_uniform6': dominated})
    return result


def generate(archive, capture_archive, output):
    reports, attachments, provenance = load_archives([archive, capture_archive])
    actual = [(name, entry, report) for name, entry, report in reports if report.get('kind') == 'causal-cache-cell-error-proxy-screen']
    captures = [(name, entry, report) for name, entry, report in reports if report.get('kind') == 'wan-real-video-causal-capture']
    if len(actual) != 1 or len(captures) != 1:
        raise ValueError('one proxy campaign and one native capture required')
    name, _, report = actual[0]
    capture_name, capture_entry, capture = captures[0]
    root = Path(__file__).resolve().parents[1]
    for document in (report, capture):
        verify_source(document, root)
    if (report['capture_sha256'] != capture_entry['source_sha256'] or report['checkpoint'] != capture['checkpoint']
            or report['settings']['widths'] != [3, 4, 6, 8]
            or report['settings']['tolerances'] != [.02, .05, .1, .2]):
        raise ValueError('matched native capture and declared v1 policy grid required')
    checkpoint = capture['checkpoint']
    weight_path = Path(hf_hub_download(checkpoint['repository'], 'vae/diffusion_pytorch_model.safetensors',
                                     revision=checkpoint['revision'], local_files_only=True))
    if hashlib.sha256(weight_path.read_bytes()).hexdigest() != checkpoint['files_sha256']['vae/diffusion_pytorch_model.safetensors']:
        raise ValueError('pinned receiving weights differ')
    decisions = {record['call']: record for record in report['decisions']}
    grouped = {}
    for row in report['rows']:
        grouped.setdefault(row['call'], []).append(row)
    expected = {index for index, call in enumerate(capture['calls'])
                if 'arrays' in call and call['layer'].endswith(('.conv1', '.conv2'))
                and call['cache_shape'] is not None and call['cache_shape'][2] > 0}
    if set(decisions) != expected or set(grouped) != expected or len(decisions) != len(report['decisions']):
        raise ValueError('complete unique causal-history call coverage required')
    policies = {(f'uniform{bits}', None) for bits in (3, 4, 6, 8, 9)}
    policies |= {(norm, tolerance) for norm in ('l2', 'linf') for tolerance in (.02, .05, .1, .2)}
    audits = []
    with safe_open(weight_path, framework='pt', device='cpu') as weights:
        for index in sorted(expected):
            call = capture['calls'][index]
            rows = grouped[index]
            if (len(rows) != len(policies) or {(row['policy'], row['tolerance']) for row in rows} != policies
                    or any(row['layer'] != call['layer'] or row['group'] != gcd(128, call['input_shape'][1]) for row in rows)):
                raise ValueError('complete matched per-call policies and physical source groups required')
            source_path = attachments[f'{capture_name}/{call["arrays"]}']
            decision = decisions[index]
            decision_path = attachments[decision['arrays'].removeprefix('results/')]
            for path, digest in ((source_path, call['arrays_sha256']), (decision_path, decision['arrays_sha256'])):
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError('native source or decision container changed')
            with np.load(source_path, allow_pickle=False) as data, np.load(decision_path, allow_pickle=False) as arrays:
                tags = [row['policy'] if row['tolerance'] is None else f'{row["policy"]}-{row["tolerance"]:g}' for row in rows]
                keys = {'reference_output'} | {f'{tag}-{field}' for tag in tags for field in ('widths', 'input-bound', 'output-error')}
                if set(arrays.files) != keys:
                    raise ValueError('complete decision, bound and output-error arrays required')
                weight = weights.get_tensor(f'decoder.{call["layer"]}.weight').bfloat16().float().numpy().astype(np.float64)
                audits.append(audit_call(call, data, weight, rows, arrays, report['settings']['widths']))
    output.mkdir(parents=True, exist_ok=False)
    summary_rows = policy_rows(report['rows'])
    write_table(output / 'policies.csv', summary_rows)
    write_table(output / 'calls.csv', audits)
    summary = {'schema': 1, 'campaign': name, 'call_audits': audits, 'policy_summary': summary_rows,
               'independent_policy_decisions': sum(row['policies'] for row in audits), 'archive_provenance': provenance,
               'limitations': [
                   'Independent NumPy rounding from original BF16 values does not use the continuation codec',
                   'Every selected width, stored bound, local FP64 output-error array and rate estimate is reconstructed',
                   'Effective rates include hypothetical9-byte cell descriptors and an8-byte terminal offset; mixed physical storage is not implemented',
                   'Per-call local error distributions are not complete-network quality or global error norms across layers',
                   'The deployment uniform baseline needs no adaptive selector; worker candidate-work fields describe reference/proposed candidate analysis, not measured uniform overhead',
                   'No extra oracle GEMM belongs in the deployed controller; no chip latency, energy or novelty claim']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({'native_calls': len(audits), 'independent_policy_decisions': summary['independent_policy_decisions']}), flush=True)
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
