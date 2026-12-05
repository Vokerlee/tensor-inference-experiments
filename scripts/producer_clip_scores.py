"""Small live-block clipping controls with optional prepared weight diagonals.

These are known squared-error objectives, not a new quantization algorithm.
No receiving product or calibration activation enters selection. The weighted
diagonal is an approximate local score, not a bound or full-network sensitivity.
"""

from dataclasses import dataclass

import numpy as np
import torch

from array_evidence_audit import array_identity
from producer_grid import ProducerGrid
from winograd_input_encoding import scale_exponents


OFFSETS = (0, -1, -2, 1)
LIVE_CANDIDATES = 3  # Double-step row is a dominated diagnostic, not live search.
POLICIES = (
    "absmax",
    "fixed-half",
    "fixed-quarter",
    "source-sse",
    "weight-diagonal-sse",
)


@dataclass(frozen=True)
class ScoreTable:
    values: np.ndarray
    base_exponents: np.ndarray
    scores: np.ndarray
    weighted_scores: np.ndarray
    valid: np.ndarray
    weights: np.ndarray
    shape: tuple


def sum128(values):
    """Declared balanced FP32 adjacent-pair tree over the channel dimension."""
    if values.dtype != np.float32 or values.shape[2] != 128:
        raise ValueError("FP32 producer groups of128 required")
    current = values
    while current.shape[2] > 1:
        current = current[:, :, 0::2] + current[:, :, 1::2]
    return current[:, :, 0]


def prepare_diagonal(weights):
    """Offline FP32 channel energies from fixed O,C,3,3 convolution weights."""
    if (
        weights.dtype != np.float32
        or weights.ndim != 4
        or weights.shape[-2:] != (3, 3)
        or min(weights.shape) < 1
        or not np.isfinite(weights).all()
    ):
        raise ValueError("finite FP32 O,C,3,3 weights required")
    diagonal = np.square(weights.astype(np.float64)).sum((0, 2, 3)).astype(np.float32)
    if not np.isfinite(diagonal).all():
        raise ValueError("prepared diagonal exceeds finite FP32 domain")
    return diagonal


def candidate(values, exponent):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        step = np.ldexp(np.ones(exponent.shape, np.float32), exponent)
        ratio = np.ldexp(values, -exponent[:, :, None])
        rounded = np.rint(ratio)
        codes = np.clip(rounded, -127, 127).astype(np.int8)
        reconstructed = np.ldexp(codes.astype(np.float32), exponent[:, :, None])
    valid = (step > 0) & np.isfinite(step) & np.isfinite(reconstructed).all(2)
    return codes, reconstructed, rounded, valid


def table(patches, diagonal):
    if (
        patches.dtype != np.float32
        or patches.ndim != 4
        or patches.shape[-2:] != (6, 6)
        or min(patches.shape) < 1
        or not np.isfinite(patches).all()
    ):
        raise ValueError("finite FP32 R,C,6,6 patches required")
    if (
        diagonal.dtype != np.float32
        or diagonal.shape != (patches.shape[1],)
        or not np.isfinite(diagonal).all()
        or (diagonal < 0).any()
    ):
        raise ValueError(
            "one finite nonnegative FP32 weight energy per channel required"
        )
    padded = np.pad(patches, ((0, 0), (0, (-patches.shape[1]) % 128), (0, 0), (0, 0)))
    values = padded.reshape(len(patches), -1, 128, 6, 6)
    maximum = np.abs(values).max(2)
    base = scale_exponents(torch.from_numpy(maximum), 8).numpy()
    weights = np.pad(diagonal, (0, (-len(diagonal)) % 128)).reshape(1, -1, 128, 1, 1)
    errors, weighted, valid = [], [], []
    for offset in OFFSETS:
        _, reconstructed, _, supported = candidate(values, base + offset)
        with np.errstate(over="ignore", invalid="ignore"):
            squared = np.square(reconstructed - values)
            source_score = sum128(squared)
            receiving_score = sum128(squared * weights)
        supported &= np.isfinite(source_score) & np.isfinite(receiving_score)
        errors.append(np.where(supported, source_score, np.float32(np.inf)))
        weighted.append(np.where(supported, receiving_score, np.float32(np.inf)))
        valid.append(supported)
    valid = np.stack(valid)
    # Absmax contains every input. Its nearest-even grid weakly dominates the
    # nested double-step grid for every nonnegative diagonal score.
    comparable = valid[0] & valid[3]
    assert (errors[0][comparable] <= errors[3][comparable]).all()
    assert (weighted[0][comparable] <= weighted[3][comparable]).all()
    if not valid[0].all():
        raise ValueError("base source or score exceeds the finite FP32 score contract")
    return ScoreTable(
        values,
        base,
        np.stack(errors),
        np.stack(weighted),
        valid,
        weights,
        tuple(patches.shape),
    )


def select(scores, policy):
    if policy not in POLICIES:
        raise ValueError("unknown clipping policy")
    if policy in POLICIES[:3]:
        index = POLICIES.index(policy)
        if not scores.valid[index].all():
            raise ValueError("fixed clipping control is outside the score contract")
        choices = np.full(scores.base_exponents.shape, index, np.uint8)
    else:
        objective = scores.scores if policy == "source-sse" else scores.weighted_scores
        choices = objective[:LIVE_CANDIDATES].argmin(0).astype(np.uint8)
    # Ties prefer the first candidate: absmax, then half, quarter, double step.
    offsets = np.asarray(OFFSETS, np.int32)[choices]
    exponent = scores.base_exponents + offsets
    codes, reconstructed, rounded, valid = candidate(scores.values, exponent)
    assert valid.all()
    source_score = np.take_along_axis(scores.scores, choices[None], axis=0)[0]
    weighted_score = np.take_along_axis(scores.weighted_scores, choices[None], axis=0)[
        0
    ]
    shape = (scores.shape[0], -1, 6, 6)
    grid = ProducerGrid(
        torch.from_numpy(codes.reshape(shape)),
        torch.from_numpy(exponent),
        scores.shape,
        128,
        1,
        8,
    )
    histogram = {str(offset): int((offsets == offset).sum()) for offset in OFFSETS}
    observed = scores.values.size
    scored = policy in POLICIES[3:]
    metadata_bytes = scores.shape[1] * 4 if policy == "weight-diagonal-sse" else 0
    return (
        grid,
        choices,
        dict(
            policy=policy,
            producer_codes=array_identity(grid.codes.numpy()),
            producer_exponents=array_identity(exponent),
            selected_offset_histogram=histogram,
            code_saturation_values=int((np.abs(rounded) > 127).sum()),
            source_score_sum_fp64=float(source_score.astype(np.float64).sum()),
            diagonal_score_sum_fp64=float(weighted_score.astype(np.float64).sum()),
            code_values=observed,
            cell_count=choices.size,
            unsupported_candidate_cells=int((~scores.valid).sum()),
            logical_candidate_encodings=observed * (LIVE_CANDIDATES if scored else 1),
            logical_score_squares=observed * LIVE_CANDIDATES if scored else 0,
            logical_weight_multiplications=(
                observed * LIVE_CANDIDATES if policy == "weight-diagonal-sse" else 0
            ),
            logical_tree_adds=choices.size * 127 * LIVE_CANDIDATES if scored else 0,
            prepared_channel_metadata_bytes=metadata_bytes,
            raw_fp32_bytes_per_staged_cell=512,
            score_contract="FP32 squared residual and balanced128 adjacent-pair tree; prepared FP32 channel energies",
        ),
    )
