"""Audit one retained volume layer under a declared common code per tile."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from folded_volume_calendar import Calendar
from inverse_fanout import A, CODES, CORNERS
from ltx_return_weights import ARCHIVE, load_layer
from narrow_filtering import BT, G


PATCH_HASH = "9700658af5530121d91cb04528117280d24297c917468aa0955d07f28f794c4f"
CODE_HASH = "bbd740571cf6c7af038aff415fecde49f4b34b98ba1f6f5f8e3b528ec00f9219"


def cube(matrix):
    m = np.asarray(matrix, dtype=np.float64)
    return np.kron(m, np.kron(m, m))


def weights(file):
    identity, words = load_layer(file)
    raw = (np.frombuffer(words, dtype="<u2").astype("<u4") << 16).view("<f4")
    w = raw.astype(np.float64).reshape(1024, 256, 27)
    peak = np.max(np.abs(w), axis=(1, 2), keepdims=True)
    codes = np.rint(w * 127 / np.where(peak == 0, 1, peak))
    assert hashlib.sha256(codes.astype(np.int8).tobytes()).hexdigest() == CODE_HASH
    return identity, codes


def patches():
    archive = ARCHIVE / "ltx-bitchecked-native256-20261202" / "call033.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == PATCH_HASH
    with np.load(archive, allow_pickle=False) as record:
        x = record["patches"].astype(np.float64)
        positions = record["positions"].tolist()
    assert x.shape == (8, 256, 4, 6, 6)
    return np.stack([p[:, :, i:i+4, j:j+4] for p in x for i in (0, 2) for j in (0, 2)]), positions


def exact_returns(inputs, filters):
    # All products and sums are integral and fit exactly in binary64 here.
    t = len(inputs)
    source = inputs.reshape(t, 256, 64) @ cube(BT).T
    grid = (filters @ cube(G).T).transpose(2, 1, 0).copy()
    norm = np.max(np.abs(grid).sum(axis=1), axis=1)
    assert np.all(norm * 32 <= 2**24)
    full_code_safe = norm * 128 <= 2**24
    fast = ((source.min(axis=1) >= -128) & (source.max(axis=1) <= 127)
            & full_code_safe[None, :])
    partials = np.empty((t, 64, 1024))
    detail = []
    for i, plane in enumerate(CODES):
        x = source[:, :, i]
        high = np.floor((x+16)/32)
        high[fast[:, i]] = 0
        low = x - high*32
        assert np.all((low >= -128) & (low <= 127))
        sums = []
        for digit in (low, high):
            dot = digit @ grid[i]
            returned = dot.astype(np.float32)
            assert np.array_equal(returned, dot)
            sums.append(returned.astype(np.int64))
        partials[:, i] = sums[0] + 32*sums[1]
        detail.append(dict(plane=plane, maximum_column_norm=int(norm[i]),
                           short_safe=bool(full_code_safe[i]), short=int(fast[:, i].sum())))
    spatial = np.einsum("op,tpj->toj", cube(A), partials, optimize=True) / 8
    for i, (z, y, x) in enumerate(CORNERS):
        rows = inputs[:, :, z:z+3, y:y+3, x:x+3].reshape(t, -1)
        reference = rows @ filters.reshape(1024, -1).T
        assert np.array_equal(reference, spatial[:, i])
    return fast, detail, spatial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    identity, filters = weights(args.checkpoint)
    values, positions = patches()
    peaks = np.max(np.abs(values).reshape(32, -1), axis=1)
    assert np.all(peaks > 0)
    inputs = np.rint(127 * values / peaks[:, None, None, None, None])
    fast, detail, spatial = exact_returns(inputs, filters)
    counts = fast.sum(axis=1)
    mixed = (2-fast.T.astype(int)).tolist()
    calendars = {str(n): Calendar(512).check([[n]*512 for _ in CODES]) for n in (1, 2)}
    # This repeats a routing pattern to stress the scheduler, not to predict unobserved values.
    calendars["repeated_pattern"] = Calendar(512).check([row*16 for row in mixed])
    summary = dict(tiles=len(inputs), planes_per_tile=64, short=int(counts.sum()),
                   long=int(fast.size - counts.sum()), minimum_short=int(min(counts)),
                   maximum_short=int(max(counts)), average_short=float(np.mean(counts)),
                   full_short_alphabet_planes=sum(int(p["short_safe"]) for p in detail),
                   maximum_norm=max(p["maximum_column_norm"] for p in detail),
                   distinct_output_scalars=int(spatial.size), mismatches=0)
    result = dict(summary=summary, calendars=calendars, source=identity, positions=positions,
                  peaks=peaks.tolist(), short_mask=fast.astype(int).tolist(), detail=detail,
                  integer_output_digest=hashlib.sha256(spatial.astype("<i4").tobytes()).hexdigest(),
                  numpy_version=np.__version__)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
