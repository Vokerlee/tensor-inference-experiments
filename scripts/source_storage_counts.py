"""Count simple lossless fine-code streams under an explicit sequential contract.

These are complete code/scale/cell-tag sizes, not deployed encoders or physical
transactions. A sequential reader needs no stored per-cell offsets; a random
reader or different bank layout requires separate metadata and cost.
"""

import numpy as np


def fine8_counts(fine, valid_width):
    if fine.dtype != np.int8 or fine.ndim != 3 or valid_width < 1 or valid_width % 32:
        raise ValueError("INT8 groups and whole32-value valid source rows required")
    rows = fine.shape[0]
    if valid_width > fine.shape[1] * fine.shape[2]:
        raise ValueError("valid source exceeds padded rows")
    cells = fine.reshape(rows, -1)[:, :valid_width].reshape(-1, 32).astype(np.int16)
    minimum, maximum = cells.min(-1), cells.max(-1)
    nonzero = (minimum != 0) | (maximum != 0)
    signed = np.zeros(len(cells), dtype=np.uint8)
    delta = np.zeros(len(cells), dtype=np.uint8)
    for bits in range(1, 9):
        signed[
            (signed == 0)
            & nonzero
            & (minimum >= -(1 << (bits - 1)))
            & (maximum < 1 << (bits - 1))
        ] = bits
        delta[(delta == 0) & (maximum != minimum) & (maximum - minimum < 1 << bits)] = (
            bits
        )
    scales = fine.shape[0] * fine.shape[1] * 4
    signed_hist = np.bincount(signed, minlength=9)
    delta_hist = np.bincount(delta, minlength=9)
    return {
        "fine8_code_and_scale_bytes": rows * valid_width + scales,
        "signed_width32_bytes": int(4 * signed.sum(dtype=np.uint64))
        + len(cells)
        + scales,
        "base_delta32_bytes": int(4 * delta.sum(dtype=np.uint64))
        + 2 * len(cells)
        + scales,
        "signed_width_histogram": signed_hist.tolist(),
        "delta_width_histogram": delta_hist.tolist(),
        "cells": len(cells),
        "scale_bytes": scales,
        "scope": __doc__,
    }
