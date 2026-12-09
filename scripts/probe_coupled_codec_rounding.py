"""Saved-source finite rounding/codec frontier; never loads model weights."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from coupled_codec_rounding import (
    LEVELS, container_bytes, expected_metrics, finite_grid, native_bytes,
    policies, sample_joint,
)


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (247022, 247023, 247024, 247025)
NAMES = ('rne', 'independent', 'common', 'equality', 'budget', 'sorted_oracle', 'budget_rne_guard')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(source, *, shared):
    grid = finite_grid(source, shared=shared)
    scale_exp = np.frexp(grid['scale'])[1] - 1
    assert np.all((-128 <= scale_exp) & (scale_exp <= 127))
    laws, ledger = policies(grid)
    rne_error = LEVELS[grid['nearest']] * grid['scale'] - source
    rne_sse = np.sum((-2 * rne_error[0] + 3 * rne_error[1])**2, axis=-1)
    rne_equal = np.sum(grid['nearest'][0] == grid['nearest'][1], axis=-1)
    payload = {f'ledger_{key}': value for key, value in ledger.items()}
    payload['reference_norm2'] = np.sum((-2 * source[0] + 3 * source[1])**2, axis=-1)
    metrics = {name: expected_metrics(source, grid, laws.get(name)) for name in NAMES[1:-1]}
    metrics['rne'] = dict(sse=rne_sse, equal=rne_equal)
    # This additional control selects its rounding distribution before coins.
    # It sacrifices fixed SR marginals on fallback groups and pays two local
    # expected-error evaluations. It is not the fixed-marginal theorem itself.
    guard = metrics['budget']['sse'] <= rne_sse
    payload['rne_guard_admitted'] = guard
    metrics['budget_rne_guard'] = {
        key: np.where(guard, metrics['budget'][key], metrics['rne'][key]) for key in ('sse', 'equal')}
    for name in NAMES:
        for key, value in metrics[name].items():
            payload[f'{name}_{key}'] = value
    for name in ('budget', 'sorted_oracle'):
        assert np.all(metrics[name]['sse'] <= metrics['independent']['sse'] + 1e-10)
    assert np.all(metrics['budget_rne_guard']['sse'] <= rne_sse)
    for name in NAMES:
        body_records, aligned_records, realized_sse = [], [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            u = rng.integers(0, 256, source.shape[1:], dtype=np.uint16)
            if name == 'rne':
                indices = grid['nearest']
            else:
                if name == 'independent':
                    v = rng.integers(0, 256, source.shape[1:], dtype=np.uint16)
                    choices = np.stack((u < grid['ticks'][0], v < grid['ticks'][1]))
                else:
                    choices = sample_joint(grid['ticks'], laws.get(name, laws['budget']), u)
                indices = np.where(choices, grid['upper'], grid['lower'])
                if name == 'budget_rne_guard':
                    indices = np.where(guard[None, ..., None], indices, grid['nearest'])
            encoding = container_bytes(native_bytes(indices))
            body_records.append(encoding['body'])
            aligned_records.append(encoding['aligned_bytes'])
            error = LEVELS[indices] * grid['scale'] - source
            realized_sse.append(np.sum((-2 * error[0] + 3 * error[1])**2, axis=-1))
        payload[f'{name}_body'] = np.stack(body_records)
        payload[f'{name}_aligned_bytes'] = np.stack(aligned_records)
        payload[f'{name}_realized_sse'] = np.stack(realized_sse)
    summary = {}
    baseline = payload['rne_aligned_bytes'].sum(axis=(1, 2))
    for name in NAMES:
        totals = payload[f'{name}_aligned_bytes'].sum(axis=(1, 2))
        summary[name] = dict(expected_sse=float(metrics[name]['sse'].sum()),
                             expected_equal_scalars=float(metrics[name]['equal'].sum()),
                             aligned_bytes_by_seed=totals.tolist(),
                             bytes_saved_fraction_by_seed=(1 - totals / baseline).tolist(),
                             raw_body_bytes_by_seed=payload[f'{name}_body'].sum(axis=(1, 2, 3)).tolist())
    return payload, dict(paired_vectors=int(rne_sse.size),
                          source_norm2=float(payload['reference_norm2'].sum()),
                          rne_guard_admitted=int(guard.sum()), policies=summary)


def run(destination):
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', scope=__doc__, seeds=SEEDS,
                  experiments_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  source_sha256={name: sha256(Path(__file__).with_name(name)) for name in (
                      'coupled_codec_rounding.py', 'probe_coupled_codec_rounding.py',
                      'paired_rounding_bounds.py', 'control_first_projection.py')},
                  numerical_contract='finite 8-bit half-up probabilities, iid ideal byte law within each pair-group; PRNG samples for codec sizes',
                  codec_contract='lossless sizing model, temporal cohort reset, 4-bit modes/branch, signed-byte POT scales, separate 64B header/body alignment per 16 paired rows',
                  pretest='at least 1% aligned-byte saving versus RNE with identical codec in every one of four pilot seeds, aggregate expected guided-input SSE <= RNE; either fixed scale mode',
                  physical_scope='source-container bytes only; two decoded K256 vectors and N128 FP32 outputs remain; no NPU timing, energy or full-network quality',
                  calls=[], totals={})
    for capture in ('ltx-contiguous-block0-20261207', 'ltx-contiguous-depth-20261207'):
        folder = ROOT / 'results' / capture
        parent = json.loads((folder / 'report.json').read_text())
        assert parent['status'] == 'complete' and parent['settings']['guidance_scale'] == 3.
        for index, call in enumerate(parent['calls']):
            path = folder / call['arrays']
            assert sha256(path) == call['arrays_sha256']
            with np.load(path, allow_pickle=False) as archive:
                words = archive['bf16_bits']
            assert words.dtype == np.uint16 and list(words.shape) == call['input_shape']
            assert hashlib.sha256(words.tobytes()).hexdigest() == call['bf16_bits_identity']['sha256']
            assert call['batch_boundaries'] == [0, words.shape[1], 2 * words.shape[1]]
            source = (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            source = source.reshape(2, words.shape[1], -1, 256)
            assert np.all(np.isfinite(source))
            payload, summaries = {}, {}
            for mode in ('independent_scales', 'shared_scale'):
                data, summaries[mode] = evaluate(source, shared=mode == 'shared_scale')
                payload.update({f'{mode}_{key}': value for key, value in data.items()})
            name = f'{capture}-{index:02d}-statistics.npz'
            np.savez_compressed(destination / name, **payload)
            report['calls'].append(dict(capture=capture, capture_report_sha256=sha256(folder / 'report.json'),
                                       source_path=str(path.relative_to(ROOT)), source_sha256=sha256(path),
                                       source_bits_sha256=call['bf16_bits_identity']['sha256'],
                                       step=call['step'], block=call['block'], operation=call['operation'],
                                       shape=list(words.shape), statistics=name,
                                       statistics_sha256=sha256(destination / name), summaries=summaries))
            (destination / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(dict(capture=capture, call=index, summaries=summaries)), flush=True)
    for mode in ('independent_scales', 'shared_scale'):
        rows = [call['summaries'][mode] for call in report['calls']]
        total = dict(paired_vectors=sum(row['paired_vectors'] for row in rows),
                     source_norm2=sum(row['source_norm2'] for row in rows),
                     rne_guard_admitted=sum(row['rne_guard_admitted'] for row in rows), policies={})
        rne_bytes = np.sum([row['policies']['rne']['aligned_bytes_by_seed'] for row in rows], axis=0)
        rne_risk = sum(row['policies']['rne']['expected_sse'] for row in rows)
        for name in NAMES:
            size = np.sum([row['policies'][name]['aligned_bytes_by_seed'] for row in rows], axis=0)
            risk = sum(row['policies'][name]['expected_sse'] for row in rows)
            savings = 1 - size / rne_bytes
            total['policies'][name] = dict(expected_sse=risk, expected_sse_ratio_rne=risk / rne_risk,
                                          input_relative_rmse=float(np.sqrt(risk / total['source_norm2'])),
                                          aligned_bytes_by_seed=size.tolist(), savings_by_seed=savings.tolist(),
                                          gate_passes=bool(np.all(savings >= .01) and risk <= rne_risk))
        report['totals'][mode] = total
    report['status'] = 'complete'
    (destination / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['totals']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    run(parser.parse_args().destination.resolve())
