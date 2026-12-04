"""Whole-vector arithmetic recoding and an ordinary per-byte BIC comparator.

Bit activity is a boundary count, not energy. Per-byte BIC requires decoding;
its flags cannot be recovered by one whole-vector arithmetic correction.
"""

import numpy as np


POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
MODES = ("raw", "negate", "complement", "segmented-bic8")


def transitions(left, right):
    return int(POP[np.bitwise_xor(left, right)].sum())


def encode_stream(values, mode):
    q = np.asarray(values)
    if (
        q.ndim != 2
        or min(q.shape) < 1
        or q.dtype.kind not in "iu"
        or np.any(q < -127)
        or np.any(q > 127)
        or mode not in MODES
    ):
        raise ValueError("nonempty symmetric INT8 rows and a supported mode required")
    q = q.astype(np.int16)
    previous = np.zeros(q.shape[1], np.uint8)
    previous_flag = np.zeros(q.shape[1] if mode == "segmented-bic8" else 1, np.uint8)
    totals = dict(
        payload_toggles=0,
        tag_toggles=0,
        flipped_rows=0,
        changed_to_nonzero=0,
        changed_to_zero=0,
    )
    encoded_rows, flags = [], []
    for row in q:
        raw = row.astype(np.int8).view(np.uint8)
        if mode == "raw":
            encoded, flag = raw, np.zeros(1, np.uint8)
        elif mode == "segmented-bic8":
            h = POP[raw ^ previous]
            flag = ((8 - h) + (1 - previous_flag) < h + previous_flag).astype(np.uint8)
            encoded = raw ^ np.where(flag, 255, 0).astype(np.uint8)
        else:
            other = (
                (-row if mode == "negate" else -row - 1).astype(np.int8).view(np.uint8)
            )
            normal = transitions(raw, previous) + int(previous_flag[0])
            alternative = transitions(other, previous) + int(1 - previous_flag[0])
            invert = alternative < normal
            flag = np.array([invert], np.uint8)
            encoded = other if invert else raw
        totals["payload_toggles"] += transitions(encoded, previous)
        totals["tag_toggles"] += int(np.sum(flag != previous_flag))
        totals["flipped_rows"] += int(np.any(flag))
        restored = encoded.view(np.int8)
        totals["changed_to_nonzero"] += int(np.sum((row == 0) & (restored != 0)))
        totals["changed_to_zero"] += int(np.sum((row != 0) & (restored == 0)))
        encoded_rows.append(encoded.copy())
        flags.append(flag.copy())
        previous, previous_flag = encoded, flag
    return np.stack(encoded_rows), np.stack(flags), totals


def recover_integer_products(products, weights, flags, mode):
    """Only one flag per complete reduction supports this output-only recovery.

    Matrix products are supplied by the existing array. Weight column sums are
    prepared once per context. INT64 is an offline arithmetic oracle here.
    """
    p, w = np.asarray(products, np.int64), np.asarray(weights, np.int64)
    flag = np.asarray(flags)
    if mode not in ("negate", "complement") or flag.shape != (p.shape[0], 1):
        raise ValueError("whole-vector negation/complement flags required")
    changed = -p if mode == "negate" else -p - w.sum(axis=0)
    return np.where(flag != 0, changed, p)
