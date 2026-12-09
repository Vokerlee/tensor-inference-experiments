"""Independent native-Torch, four-outcome risk and lookup-width source replay.

No numerical producer module is imported. Requires only the original owned
captures and statistics, not weights, model execution or network access.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


NAMES = ('rne', 'independent', 'common', 'equality', 'budget', 'sorted_oracle', 'budget_rne_guard')
UNSIGNED = np.asarray([n.bit_length() for n in range(256)], dtype=np.uint8)
SIGNED = np.asarray([next(bits for bits in range(10) if (
    n == 0 if bits == 0 else -(1 << (bits - 1)) <= n < (1 << (bits - 1))))
    for n in range(-255, 256)], dtype=np.uint8)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def body_count(codes):
    def widths(values, signed=False):
        bits = SIGNED[values + 255] if signed else UNSIGNED[values]
        return 8 + 2 * bits.reshape(*values.shape[:-1], 16, 16).max(axis=-1).sum(axis=-1)

    count = np.minimum(256, np.minimum(32 + (codes != 0).sum(axis=-1), widths(codes)))
    previous = np.concatenate((codes[:, :1], codes[:, :-1]), axis=1)
    temporal = np.minimum(widths(codes ^ previous), widths(codes.astype(np.int16) - previous, True))
    temporal = np.where((codes == previous).all(axis=-1), 0, temporal)
    temporal[:, np.arange(codes.shape[1]) % 16 == 0] = 256
    count = np.minimum(count, temporal)
    cross = np.minimum(32 + (codes[1] != codes[0]).sum(axis=-1),
                       np.minimum(widths(codes[1] ^ codes[0]), widths(codes[1].astype(np.int16) - codes[0], True)))
    count[1] = np.minimum(count[1], np.where((codes[0] == codes[1]).all(axis=-1), 0, cross))
    size = count.sum(axis=0).reshape(-1, 16, codes.shape[2]).sum(axis=1)
    return count, ((size + 63) // 64) * 64 + 64


def reconstruct(source, shared):
    maximum = np.max(np.abs(source), axis=-1, keepdims=True)
    if shared:
        maximum = maximum.max(axis=0, keepdims=True)
    m, e = np.frexp(maximum)
    scale_exp = np.where(maximum > 0, e - 9 + (m > .875), 0)
    scale = np.ldexp(np.ones_like(maximum), scale_exp)
    normalized = source / scale
    raw = torch.arange(256, dtype=torch.int16).to(torch.uint8).view(torch.float8_e4m3fn).float().numpy()
    levels = np.asarray(sorted({float(x) for x in raw if np.isfinite(x)}))
    native = torch.from_numpy(normalized.copy()).to(torch.float8_e4m3fn).float().numpy().astype(np.float64)
    nearest = np.searchsorted(levels, native)
    low, high = nearest - (native > normalized), nearest + (native < normalized)
    gap = levels[high] - levels[low]
    p = np.divide(normalized - levels[low], gap, out=np.zeros_like(normalized), where=gap > 0)
    ticks = np.floor(256 * p + .5).astype(np.int64)
    plus = np.minimum(ticks[0], ticks[1])
    minus = np.maximum(0, ticks.sum(axis=0) - 256)
    product = gap[0] * gap[1]
    exponent = np.zeros_like(plus)
    nonzero = product > 0
    exponent[nonzero] = np.log2(product[nonzero]).astype(np.int64)
    base = np.min(np.where(nonzero, exponent, 1000), axis=-1, keepdims=True)
    weight = np.where(nonzero, np.left_shift(np.int64(1), np.where(nonzero, exponent - base, 0)), 0)
    credit = np.sum(weight * (256 * plus - ticks[0] * ticks[1]), axis=-1)
    derivative = ((low[0] == low[1]).astype(np.int64) - (low[0] == high[1])
                  - (high[0] == low[1]) + (high[0] == high[1]))
    eligible = derivative < 0
    allowance = np.where(eligible, plus - minus, 0)
    loss = np.sum(256 * weight * allowance, axis=-1)
    ratio = np.full_like(credit, 256)
    np.floor_divide(256 * credit, loss, out=ratio, where=loss != 0)
    ratio = np.minimum(ratio, 256)
    laws = dict(common=plus, equality=np.where(eligible, minus, plus),
                budget=plus - ratio[..., None] * allowance // 256)
    ordering = np.argsort(np.where(eligible, weight, np.int64(2**62)), axis=-1, kind='stable')
    ordered_weight = np.take_along_axis(weight, ordering, axis=-1)
    ordered_allowance = np.take_along_axis(allowance, ordering, axis=-1)
    cost = 256 * ordered_weight * ordered_allowance
    remaining = np.maximum(credit[..., None] - np.cumsum(cost, axis=-1) + cost, 0)
    spending = ordered_allowance.copy()
    np.floor_divide(remaining, 256 * ordered_weight, out=spending, where=ordered_weight > 0)
    spending = np.minimum(spending, ordered_allowance)
    decrement = np.zeros_like(plus)
    np.put_along_axis(decrement, ordering, spending, axis=-1)
    laws['sorted_oracle'] = plus - decrement
    for name in ('budget', 'sorted_oracle'):
        assert np.all(np.sum(weight * (256 * laws[name] - ticks[0] * ticks[1]), axis=-1) >= 0)
    ledger = dict(credit=credit, loss=loss, ratio=ratio, eligible=eligible.sum(axis=-1))
    return levels, scale, low, high, nearest, ticks, laws, ledger


def replay(source, shared, stored, seeds):
    levels, scale, low, high, nearest, ticks, laws, ledger = reconstruct(source, shared)
    for key, value in ledger.items():
        assert np.array_equal(stored[f'ledger_{key}'], value), key
    probabilities = ticks / 256
    metrics = {}
    for name in NAMES[:-1]:
        if name == 'rne':
            errors = levels[nearest] * scale - source
            risk = (-2 * errors[0] + 3 * errors[1])**2
            equality = nearest[0] == nearest[1]
        else:
            r = probabilities[0] * probabilities[1] if name == 'independent' else laws[name] / 256
            masses = (1 - probabilities[0] - probabilities[1] + r,
                      probabilities[1] - r, probabilities[0] - r, r)
            risk, equality = np.zeros_like(r), np.zeros_like(r)
            for mass, a, b in zip(masses, (low[0], low[0], high[0], high[0]),
                                  (low[1], high[1], low[1], high[1]), strict=True):
                error = -2 * (levels[a] * scale[0] - source[0]) + 3 * (levels[b] * scale[-1] - source[1])
                risk += mass * error**2
                equality += mass * (a == b)
        metrics[name] = dict(sse=risk.sum(axis=-1), equal=equality.sum(axis=-1))
    # Guard selection is bound to the producer's stored pre-coin diagnostic.
    # Independently check both sides of every decision, allowing only binary64
    # evaluation-order noise (the integer SR budget itself allows no tolerance).
    guard = stored['rne_guard_admitted']
    difference = metrics['budget']['sse'] - metrics['rne']['sse']
    assert np.all(difference[guard] <= 1e-10) and np.all(difference[~guard] >= -1e-10)
    metrics['budget_rne_guard'] = {key: np.where(guard, metrics['budget'][key], metrics['rne'][key]) for key in ('sse', 'equal')}
    for name in NAMES:
        for key in ('sse', 'equal'):
            np.testing.assert_allclose(stored[f'{name}_{key}'], metrics[name][key], rtol=2e-12, atol=1e-10)
        for seed_index, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            u = rng.integers(0, 256, source.shape[1:], dtype=np.uint16)
            if name == 'rne':
                indices = nearest
            elif name == 'independent':
                v = rng.integers(0, 256, source.shape[1:], dtype=np.uint16)
                indices = np.where(np.stack((u < ticks[0], v < ticks[1])), high, low)
            else:
                r = laws['budget' if name == 'budget_rne_guard' else name]
                first = u < ticks[0]
                # Disjoint intervals [0,R) and [P0,P0+P1-R).
                second = ((0 <= u) & (u < r)) | ((ticks[0] <= u) & (u < ticks.sum(axis=0) - r))
                indices = np.where(np.stack((first, second)), high, low)
                if name == 'budget_rne_guard':
                    indices = np.where(guard[None, ..., None], indices, nearest)
            native = torch.from_numpy(levels[indices].copy()).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
            body, aligned = body_count(native)
            assert np.array_equal(stored[f'{name}_body'][seed_index], body)
            assert np.array_equal(stored[f'{name}_aligned_bytes'][seed_index], aligned)
            error = levels[indices] * scale - source
            realized = np.sum((-2 * error[0] + 3 * error[1])**2, axis=-1)
            np.testing.assert_array_equal(stored[f'{name}_realized_sse'][seed_index], realized)
    return guard.size


def audit(folder, root):
    report = json.loads((folder / 'report.json').read_text())
    assert report['status'] == 'complete'
    records = 0
    for call in report['calls']:
        path = root / call['source_path']
        assert sha256(path) == call['source_sha256']
        with np.load(path, allow_pickle=False) as archive:
            bits = archive['bf16_bits']
        assert hashlib.sha256(bits.tobytes()).hexdigest() == call['source_bits_sha256']
        source = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        source = source.reshape(2, bits.shape[1], -1, 256)
        stats = folder / call['statistics']
        assert sha256(stats) == call['statistics_sha256']
        with np.load(stats, allow_pickle=False) as archive:
            for mode in ('independent_scales', 'shared_scale'):
                prefix = mode + '_'
                stored = {key[len(prefix):]: archive[key] for key in archive.files if key.startswith(prefix)}
                records += replay(source, mode == 'shared_scale', stored, report['seeds'])
        print(json.dumps(dict(audited=call['statistics'], records=records)), flush=True)
    result = dict(status='complete', paired_mode_vectors=records,
                  sampled_body_vectors=records * 7 * 4 * 2,
                  all_integer_budget_residuals_nonnegative=True,
                  native_torch_codes_and_independent_lookup_widths=True,
                  four_outcome_expected_error_replay=True)
    (folder / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args()
    audit(arguments.folder, arguments.root)
