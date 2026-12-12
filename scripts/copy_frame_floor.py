"""Offline copy-capacity spectral diagnostics, not finite enclosures."""

import math

import numpy as np


def subset_geometry(weight, panel_width=128):
    """Retain lower spectra for every union of indivisible output panels."""
    weight = np.asarray(weight, dtype=np.float64)
    if weight.ndim != 2 or not all(weight.shape) or not np.isfinite(weight).all():
        raise ValueError("A finite nonempty receiving matrix is required")
    if not isinstance(panel_width, int) or panel_width < 1:
        raise ValueError("A positive integer panel width is required")
    outputs, inputs = weight.shape
    panels = (outputs + panel_width - 1) // panel_width
    if panels > 8:
        raise ValueError("This exhaustive diagnostic permits at most eight panels")
    blocks = [weight[first:first + panel_width] for first in range(0, outputs, panel_width)]
    grams = [block.T @ block for block in blocks]
    result = []
    for mask in range(1 << panels):
        indices = [j for j in range(panels) if mask & (1 << j)]
        rows = sum(len(blocks[j]) for j in indices)
        gram = sum((grams[j] for j in indices), np.zeros((inputs, inputs)))
        spectrum = np.linalg.eigvalsh(gram) if indices else np.zeros(inputs)
        raw = float(spectrum[0])
        result.append(dict(mask=mask, rows=rows, structural_zero=rows < inputs,
                           raw_min=raw, lower=0.0 if rows < inputs else max(0.0, raw)))
    largest = float(np.linalg.eigvalsh(sum(grams))[-1])
    return dict(shape=[outputs, inputs], panel_width=panel_width, panels=panels,
                subsets=result, lambda_max=largest,
                lower_values_are_numerical_not_certified=True)


def copy_frontier(geometry):
    """Enumerate all unlabeled partitions into at most two nonempty groups."""
    panels = geometry["panels"]
    full = (1 << panels) - 1
    table = geometry["subsets"]
    partitions = [dict(mask=mask, complement=full ^ mask,
                       lower=table[mask]["lower"] + table[full ^ mask]["lower"])
                  for mask in range(1, full + 1, 2)]
    best = min(partitions, key=lambda row: (row["lower"], row["mask"]))
    floors = [table[full]["lower"], best["lower"]]
    return dict(one_copy=floors[0], two_copies=floors[1],
                two_to_one=floors[1] / floors[0] if floors[0] > 0 else None,
                best_mask=best["mask"], partitions=partitions,
                source_error_ratio_thresholds=[
                    math.sqrt(geometry["lambda_max"] / value) if value > 0 else None
                    for value in floors],
                independent_panel_floor=sum(table[1 << j]["lower"] for j in range(panels)))
