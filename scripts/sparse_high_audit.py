"""Independent packet, gather and routing ledger checks; no producer imports."""

from collections import Counter
import struct

import numpy as np


POLICIES = {
    "degree-0": 0,
    "degree-1": 1,
    "degree-2": 2,
    "degree-4": 4,
    "degree-8": 8,
    "all": None,
}


def packets(high, raw):
    assert raw.dtype == np.uint8 and raw.ndim == 1
    steps, columns = struct.unpack_from("<HH", raw)
    assert columns == high.shape[1]
    assert steps == int(np.count_nonzero(high, axis=0).max(initial=0))
    assert len(raw) == 4 + steps * 256
    index = raw[4 : 4 + steps * 128].reshape(steps, 128)
    value = raw[4 + steps * 128 :].view(np.int8).reshape(steps, 128)
    expected_index = np.zeros((steps, 128), np.uint8)
    expected_value = np.zeros((steps, 128), np.int8)
    for channel, column in np.argwhere(high != 0):
        slot = int(np.count_nonzero(expected_value[:, column]))
        expected_index[slot, column] = channel
        expected_value[slot, column] = high[channel, column]
    np.testing.assert_array_equal(index, expected_index)
    np.testing.assert_array_equal(value, expected_value)
    reads = {}
    for banks in (32, 64, 128, 256):
        reads[str(banks)] = {}
        for multicast in (False, True):
            rounds = words = 0
            for slot in range(steps):
                addresses = [
                    int(index[slot, n]) for n in range(columns) if value[slot, n] != 0
                ]
                if multicast:
                    addresses = sorted(set(addresses))
                counts = Counter(a % banks for a in addresses)
                rounds += max(counts.values(), default=0)
                words += len(addresses)
            reads[str(banks)][str(multicast)] = dict(
                read_rounds=rounds, scalar_words=words
            )
    return dict(
        degree=steps,
        nonzeros=int(np.count_nonzero(high)),
        payload_bytes=len(raw),
        reads=reads,
    )


def split(value):
    hi = np.where((value < -127) | (value > 127), np.floor_divide(value + 64, 128), 0)
    return value - 128 * hi, hi


def transformed(source, weights):
    b = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int64)
    h = np.array([[1, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 1]], np.int64)
    tiles = (
        np.stack(
            [
                source[:, :, y : y + 4, x : x + 4]
                for y, x in [(0, 0), (0, 2), (2, 0), (2, 2)]
            ],
            1,
        )
        .reshape(-1, source.shape[1], 4, 4)
        .astype(np.int64)
    )
    left = (
        (b @ tiles @ b.T).transpose(2, 3, 0, 1).reshape(16, len(tiles), source.shape[1])
    )
    right = (
        (h @ weights.astype(np.int64) @ h.T)
        .transpose(2, 3, 1, 0)
        .reshape(16, weights.shape[1], len(weights))
    )
    direct = np.zeros(len(tiles), np.int64)
    for y in range(2):
        for x in range(2):
            window = (
                tiles[:, :, y : y + 3, x : x + 3]
                .transpose(0, 2, 3, 1)
                .reshape(len(tiles), -1)
            )
            direct += sum(
                np.any(window[:, k : k + 256] != 0, axis=1).astype(np.int64)
                for k in range(0, window.shape[1], 256)
            )
    return left, right, direct


def panel_cost(left, right, direct, descriptors, limit):
    a, w = split(left), split(right)
    live_a = np.stack([np.any(p != 0, axis=2) for p in a], axis=-1)
    live_w = np.stack([np.any(p != 0, axis=(1, 2)) for p in w], axis=-1)
    count = (live_a.sum(-1) * live_w.sum(-1)[:, None]).sum(0)
    fast = count < direct
    pair = np.zeros((2, 2), np.int64)
    planes = []
    for plane, d in enumerate(descriptors):
        admitted = d["degree"] > 0 and (limit is None or d["degree"] <= limit)
        rows = int(np.any(live_a[plane, fast], axis=-1).sum())
        old = int(live_a[plane, fast].sum()) if d["degree"] else 0
        for i in range(2):
            for j in range(2):
                if live_w[plane, j] and not (j == 1 and admitted):
                    pair[i, j] += int(live_a[plane, fast, i].sum())
        planes.append(
            dict(
                plane=plane,
                degree=d["degree"],
                high_nonzeros=d["nonzeros"],
                admitted=admitted,
                active_rows=rows,
                old_high_matrix_vectors=old,
                removed_high_matrix_vectors=old if admitted else 0,
                sparse_vector_steps=rows * d["degree"] if admitted else 0,
                sparse_nonzero_scalar_products=rows * d["nonzeros"] if admitted else 0,
                sparse_physical_lane_cells=rows * d["degree"] * 128 if admitted else 0,
                correction_shift_add_vectors=2 * rows if admitted else 0,
                static_dense_high_bank_bytes=32768 if d["degree"] else 0,
                static_ell_bytes=d["payload_bytes"] if admitted else 0,
                reads=d["reads"] if admitted else {},
            )
        )
    fallback = int(direct[~fast].sum())
    result = dict(
        original_issued_vectors=int(np.minimum(count, direct).sum()),
        issued_vectors=int(pair.sum()) + fallback,
        removed_high_matrix_vectors=sum(
            p["removed_high_matrix_vectors"] for p in planes
        ),
        fast_rows=int(fast.sum()),
        fallback_rows=int((~fast).sum()),
        fallback_vectors=fallback,
        digit_pair_vectors=pair.tolist(),
        planes=planes,
        prepared_array_bank_bytes=int(live_w.sum()) * 32768
        - sum(p["static_dense_high_bank_bytes"] for p in planes if p["admitted"]),
        prepared_ell_payload_bytes=sum(p["static_ell_bytes"] for p in planes),
    )
    return result


def aggregate(panels):
    planes = [p for panel in panels for p in panel["planes"]]
    out = {
        key: sum(p[key] for p in panels)
        for key in (
            "original_issued_vectors",
            "issued_vectors",
            "removed_high_matrix_vectors",
            "fast_rows",
            "fallback_rows",
            "fallback_vectors",
            "prepared_array_bank_bytes",
            "prepared_ell_payload_bytes",
        )
    }
    out.update(
        {
            key: sum(p[key] for p in planes)
            for key in (
                "sparse_vector_steps",
                "sparse_nonzero_scalar_products",
                "sparse_physical_lane_cells",
                "correction_shift_add_vectors",
            )
        }
    )
    out["active_removed_high_bank_loads"] = sum(
        p["admitted"] and p["active_rows"] > 0 for p in planes
    )
    out["gather_obligations"] = {
        str(b): {
            str(m): {
                key: sum(
                    p["active_rows"] * p["reads"][str(b)][str(m)][key]
                    for p in planes
                    if p["admitted"]
                )
                for key in ("read_rounds", "scalar_words")
            }
            for m in (False, True)
        }
        for b in (32, 64, 128, 256)
    }
    return out


def direct_group(source, weights):
    windows = np.lib.stride_tricks.sliding_window_view(source, (3, 3), axis=(-2, -1))
    rows = windows.transpose(0, 2, 3, 1, 4, 5).reshape(len(source) * 16, -1)
    value = (
        rows.astype(np.float64) @ weights.reshape(len(weights), -1).astype(np.float64).T
    )
    assert np.equal(value, np.rint(value)).all()
    spatial = value.reshape(len(source), 4, 4, len(weights)).transpose(0, 3, 1, 2)
    result = np.empty((4 * len(source), len(weights), 2, 2), np.int32)
    for region in range(len(source)):
        for tile, (y, x) in enumerate([(0, 0), (0, 2), (2, 0), (2, 2)]):
            result[4 * region + tile] = spatial[region, :, y : y + 2, x : x + 2]
    return result
