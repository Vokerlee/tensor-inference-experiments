"""Paired INT4/INT8 correction ceilings on archived GRN→FC2 maps.

The SVD and wide reference are offline diagnostics. No correction is computed
on a target device. The hybrid bound assumes frozen full-source gains.
"""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "reports" / "statistics"
SOURCES = DATA / "2026-12-04-spatial-grn-transport" / "spatial-grn-native224-20261204"
WEIGHTS = DATA / "2026-12-04-grn-gain-placement" / "grn-gain-placement-20261204"
GUARD = 1e-7


def manifest(directory):
    raw = gzip.decompress((directory / "report.json.gz").read_bytes())
    doc = json.loads(raw)
    assert doc["status"] == "complete"
    return {entry["layer"]: entry for entry in doc["calls"]}, sha256(raw).hexdigest()


def read_arrays(directory, entry, keys):
    path = directory / (entry["layer"] + ".npz")
    assert sha256(path.read_bytes()).hexdigest() == entry["arrays_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        return [archive[key] for key in keys]


def bf16(x):
    assert x.dtype == np.float32 and np.isfinite(x).all()
    words = x.view(np.uint32)
    rounded = (words + 0x7fff + ((words >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32).astype(np.float64)


def quantize(x, bits):
    """Cover each row segment of up to 256 values with a dyadic scale."""
    limit = (1 << (bits - 1)) - 1
    result = np.empty_like(x)
    for start in range(0, x.shape[1], 256):
        block = x[:, start:start + 256]
        peak = np.max(np.abs(block), axis=1, keepdims=True)
        exponent = np.ceil(np.log2(np.where(peak == 0, 1, peak / limit)))
        scale = np.exp2(exponent)
        assert np.all((exponent >= -128) & (exponent <= 127))
        assert np.all(peak <= scale * limit)
        assert np.all((peak == 0) | (peak > scale * limit / 2))
        result[:, start:start + 256] = np.rint(block / scale) * scale
    return result


def squared(x):
    return float(np.sum(x * x))


def rank_profile(error, budget):
    left, sigma, right = np.linalg.svd(error, full_matrices=False)
    energy = sigma ** 2
    tail = np.r_[energy[::-1].cumsum()[::-1], 0.0]
    assert np.isclose(tail[0], squared(error), rtol=1e-10, atol=0)
    r = int(np.count_nonzero(tail > budget))
    # Verify both sides of the crossover by reconstruction in output space.
    for rank in {max(0, r - 1), r}:
        residual = error - (left[:, :rank] * sigma[:rank]) @ right[:rank]
        assert abs(squared(residual) - tail[rank]) < GUARD * budget
        assert abs(tail[rank] / budget - 1) > GUARD
    return r, left, energy, tail


def payload(rows, channels, width, rank, wide):
    group_bits = 8 * ((channels + 255) // 256)
    narrow = rows - wide
    return (narrow * (4 * channels + group_bits) + wide * 16 * channels
            + 16 * rank * (narrow + width))


def hybrid(left, energy, tail, budget, channels, width):
    """Filter every rank with its most generous affordable row count."""
    rows = len(left)
    saved = 4 * rows * channels
    group_bits = 8 * ((channels + 255) // 256)
    reference = 8 * rows * channels + group_bits * rows
    squares = left ** 2
    row_energy = squares @ energy
    best, plain, worst_rank = float("inf"), float("inf"), None
    curve = []
    for r in range(len(energy) + 1):
        spare = saved - 1 - 16 * r * (rows + width)
        if spare < 0:
            break
        marginal = 12 * channels - group_bits - 16 * r
        assert marginal > 0
        t = min(rows, spare // marginal)
        assert payload(rows, channels, width, r, t) < reference
        assert t == rows or payload(rows, channels, width, r, t + 1) >= reference
        # A contraction on the right caps the first r singular values.
        # It preserves the tail beyond r while reducing the row-deletion credit.
        clipped = squares @ np.minimum(energy, energy[r] if r < len(energy) else 0)

        def top(values):
            return float(np.partition(values, rows - t)[-t:].sum()) if t else 0.0

        raw = max(0.0, tail[r] - top(row_energy))
        bound = max(raw, tail[min(r + t, len(energy))], tail[r] - top(clipped))
        assert bound <= tail[r] + GUARD * budget
        curve.append([r, int(t), float(raw / budget), float(bound / budget)])
        if bound < best:
            best, worst_rank = bound, r
        plain = min(plain, raw)
    return dict(max_dense_rank=curve[-1][0], dense_floor=float(tail[curve[-1][0]] / budget),
                rows_only=curve[0][3], plain_floor=float(plain / budget),
                hybrid_floor=float(best / budget), minimizing_rank=worst_rank, curve=curve)


def evaluate(x, gamma, weights, frozen):
    def gain(source):
        norm = np.linalg.norm(source, axis=0)
        return 1 + gamma * norm / (norm.mean() + 1e-6)

    original = gain(x)
    target = (x * original) @ weights

    def error(bits):
        q = quantize(x, bits)
        chosen = original if frozen else gain(q)
        delta = (x * original - q * chosen) @ weights
        check = target - (q * chosen) @ weights
        assert np.linalg.norm(delta - check) < 1e-10 * np.linalg.norm(delta)
        return delta

    budget = squared(error(8))
    assert budget > 0
    delta = error(4)
    rank, left, energy, tail = rank_profile(delta, budget)
    p, k = x.shape
    n = weights.shape[1]
    result = dict(int8_sse=budget, int4_sse=squared(delta), required_rank=rank,
                  tail_ratio=(tail / budget).tolist())
    for name, width in (("input", k), ("output", n)):
        if frozen:
            result[name] = hybrid(left, energy, tail, budget, k, width)
        else:
            cap = min(len(energy), (4 * p * k - 1) // (16 * (p + width)))
            result[name] = dict(max_dense_rank=cap, dense_floor=float(tail[cap] / budget))
        assert abs(result[name]["dense_floor"] - 1) > GUARD
    return result


def run():
    source, source_hash = manifest(SOURCES)
    prepared, weight_hash = manifest(WEIGHTS)
    assert len(source) == 18 and source.keys() == prepared.keys()
    cases = []
    for name in sorted(source):
        assert source[name]["eps"] == 1e-6
        x, gamma = read_arrays(SOURCES, source[name], ["source", "gamma"])
        codes, steps = read_arrays(WEIGHTS, prepared[name], ["fixed_codes", "fixed_steps"])
        k = x.shape[-1]
        x = bf16(x.reshape(-1, k))
        n = len(codes)
        assert k == 4 * n and not codes.reshape(n, -1)[:, k:].any()
        assert steps.dtype == np.float32 and np.all(steps > 0)
        w = (codes * steps[..., None]).reshape(n, -1)[:, :k].T.astype(np.float64)
        gamma = gamma.reshape(k).astype(np.float64)
        cases.append(dict(layer=name, shape=[len(x), k, n],
                          frozen=evaluate(x, gamma, w, True),
                          recomputed=evaluate(x, gamma, w, False)))
    return dict(numpy=np.__version__, source=source_hash, weights=weight_hash, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    evidence = run()
    path.mkdir(exist_ok=True, parents=True)
    (path / "profiles.json").write_text(json.dumps(evidence, allow_nan=False) + "\n")
    with (path / "summary.tsv").open("w") as stream:
        print("layer P K N need cap_in cap_out dense_in dense_out rows plain_in hybrid_in hybrid_out need_recomputed".replace(" ", "\t"), file=stream)
        for case in evidence["cases"]:
            f = case["frozen"]
            a, b = f["input"], f["output"]
            print(case["layer"], *case["shape"], f["required_rank"], a["max_dense_rank"],
                  b["max_dense_rank"], *(f"{v:.6f}" for v in (
                      a["dense_floor"], b["dense_floor"], a["rows_only"], a["plain_floor"],
                      a["hybrid_floor"], b["hybrid_floor"])),
                  case["recomputed"]["required_rank"], sep="\t", file=stream)
