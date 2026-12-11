"""Conditional sign-bank diagnostics, never extra proposed runtime GEMMs.

Candidate outputs are full offline research products. Fixed-count probes and
confidence envelopes compare conditional admission, not network-input risks.
"""

import math

import numpy as np

from bf16_probability_counts import probability_counts
from probe_receiver_witness_headroom import quantize


COUNTS = (1, 8, 16, 24, 32, 42, 63, 96, 127)
BANKS = 1024
LABELS = ("rne_control", "finite_sr_0", "finite_sr_1", "finite_sr_2")
BUDGETS = (0.02, 0.05)
CONFIDENCE_FAILURE = 0.01
COMPARISONS = 8 * len(LABELS) * len(COUNTS) * 2 * 3 * len(BUDGETS)


def candidate(values, seed=None):
    """Use A8 per-row K256 POT grids and exact BF16 finite-P256 counts."""
    result = np.empty_like(values, dtype=np.float64)
    words = (values.astype("<f4").view("<u4") >> 16).astype("<u2")
    generator = None if seed is None else np.random.Generator(np.random.PCG64(seed))
    for first in range(0, values.shape[1], 256):
        block = values[:, first:first + 256]
        nearest, exponent = quantize(block, 8, 1)
        if generator is None:
            result[:, first:first + 256] = nearest
        else:
            lower, count = probability_counts(words[:, first:first + 256], exponent)
            coins = generator.integers(0, 256, size=block.shape, dtype=np.uint16)
            result[:, first:first + 256] = np.ldexp(lower + (coins < count), exponent)
    return result


def projection_energies(output, seed, *, banks=BANKS, counts=COUNTS, batch=16):
    if (banks < 1 or batch < 1 or not counts or tuple(sorted(set(counts))) != tuple(counts)
            or counts[0] < 1 or output.ndim != 2 or not np.isfinite(output).all()):
        raise ValueError("Finite output, positive sizes and increasing probe counts required")
    generator = np.random.Generator(np.random.PCG64(seed))
    result = np.empty((banks, len(counts)), dtype=np.float64)
    maximum, columns = counts[-1], output.shape[1]
    for first in range(0, banks, batch):
        size = min(batch, banks - first)
        signs = generator.integers(0, 2, size=(size, maximum, columns), dtype=np.int8)
        signs = (signs * 2 - 1).astype(np.float64)
        projections = output @ signs.reshape(-1, columns).T
        energies = np.square(projections.reshape(len(output), size, maximum)).sum(axis=0)
        result[first:first + size] = np.cumsum(energies, axis=1)[:, np.asarray(counts) - 1]
    return result


def confidence_interval(successes, trials, *, comparisons=COMPARISONS,
                        failure=CONFIDENCE_FAILURE):
    if trials < 1 or comparisons < 1 or not 0 < failure < 1:
        raise ValueError("Positive trials/comparisons and valid confidence failure required")
    count = np.asarray(successes)
    if np.any((count < 0) | (count > trials)):
        raise ValueError("Success counts must fit the declared number of trials")
    radius = math.sqrt(math.log(2 * comparisons / failure) / (2 * trials))
    rate = count / trials
    return np.maximum(0, rate - radius), np.minimum(1, rate + radius)
