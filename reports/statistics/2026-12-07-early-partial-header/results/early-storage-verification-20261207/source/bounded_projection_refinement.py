"""Fixed-K256/N128 local projection references for live source refinement.

All weight preparation and comparator products are offline research work.
Source choices use only current input ranges/queries. Signed and unsigned
INT8 cores are proposed contracts; software time is not their hardware time.
"""

from dataclasses import dataclass

import numpy as np

from activation_high_correction import multiply as corrected_dot
from array_evidence_audit import array_identity
from affine_shared_refinement import prepare
from post_affine_control import AffineEncoding, multiply as affine_dot
from producer_affine_quant import containing_steps
from range_carry_precision import Selection, multiply as hybrid_dot, select
from winograd_precision_control import Encoding, encode
import unsigned_affine9

POLICIES = (
    "zero-point8",
    "zero-point8-unsigned",
    "old-two-div-hybrid",
    "shared-affine-half-step-s4",
    "uniform-symmetric9",
)

EXTRA_POLICIES = ("uniform-affine9-unsigned",)


@dataclass(frozen=True)
class Source:
    coarse: AffineEncoding
    old: Selection
    shared: Selection
    uniform: Encoding
    statistics: dict
    affine9: AffineEncoding | None = None


def prepare_source(values, *, affine9=False):
    if (
        type(affine9) is not bool
        or values.dtype != np.float32
        or values.ndim != 2
        or not 1 <= values.shape[0] <= 128
        or values.shape[1] % 256
        or values.shape[1] < 256
    ):
        raise ValueError("FP32 rows and complete K256 groups required")
    groups = []
    for first in range(0, values.shape[1], 256):
        x = values[None, :, first : first + 256]
        current = prepare(x)
        fine = encode(x, 9)
        old = select(x, current.coarse, fine, threshold=4, gain=1.0)
        groups.append(
            Source(
                current.coarse,
                old,
                current.selection,
                fine,
                current.statistics,
                unsigned_affine9.encode(x) if affine9 else None,
            )
        )
    return groups


def weight_bank(values):
    if (
        values.dtype != np.float32
        or values.shape != (128, 256)
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite FP32 N128/K256 weight block required")
    _, steps = containing_steps(np.abs(values).max(-1).astype(np.float64), 127, False)
    codes = np.rint(values / steps[:, None]).astype(np.int32)
    assert np.abs(codes).max() <= 127
    return codes.T.astype(np.int8)[None], steps


def product(source, weights, weight_steps, *, policy):
    if (
        policy not in (*POLICIES, *EXTRA_POLICIES)
        or weights.shape != (1, 256, 128)
        or weight_steps.dtype != np.float32
        or weight_steps.shape != (128,)
    ):
        raise ValueError("declared policy and K256/N128 W8 bank required")
    if policy == "zero-point8":
        part, _, integer, _, work = affine_dot(source.coarse, weights)
    elif policy == "zero-point8-unsigned":
        # Same quantized real values; a proposed U8xI8 core removes the
        # artificial signed-byte128 offset but retains the actual zero point.
        unsigned = (source.coarse.codes.astype(np.int16) + 128).astype(np.uint8)
        center = source.coarse.centers.astype(np.int32) - 128
        low = unsigned.astype(np.float32) @ weights.astype(np.float32)
        integer = (
            low.astype(np.int32)
            + center[..., None] * weights.sum(axis=1, dtype=np.int32)[:, None]
        )
        exact = (unsigned.astype(np.int64) + center[..., None]) @ weights.astype(
            np.int64
        )
        np.testing.assert_array_equal(integer, exact)
        assert np.abs(integer).max(initial=0) < 2**23
        part = integer.astype(np.float32) * source.coarse.steps[..., None]
        active = np.any(weights)
        offsets = int(np.count_nonzero(center)) if np.any(weights.sum(axis=1)) else 0
        work = dict(
            matrix_vectors=int(np.any(unsigned != 0, axis=-1).sum()) if active else 0,
            correction_vectors=offsets,
            padded_correction_components=128 * offsets,
            once_per_context_weight_sum_read_bytes=256 * bool(offsets),
            source_unsigned=True,
        )
    elif policy == "uniform-affine9-unsigned":
        if source.affine9 is None:
            raise ValueError("explicit affine9 preparation required")
        part, integer, work = unsigned_affine9.multiply(source.affine9, weights)
    elif policy == "uniform-symmetric9":
        part, work = corrected_dot(source.uniform.codes, weights, threshold=4)
        integer = part.astype(np.int32)
        exact = source.uniform.codes.astype(np.int64) @ weights.astype(np.int64)
        np.testing.assert_array_equal(integer, exact)
        part = integer.astype(np.float32) * source.uniform.steps[..., None]
    else:
        selected = source.old if policy == "old-two-div-hybrid" else source.shared
        part, integer, work = hybrid_dot(selected, weights, threshold=4)
    source_scaled = part[0]
    result = np.multiply(source_scaled, weight_steps[None], dtype=np.float32)
    assert np.isfinite(result).all()
    return result, integer[0], source_scaled, work


def identities(groups, policy):
    sources = []
    for group in groups:
        if policy in ("zero-point8", "zero-point8-unsigned"):
            s = group.coarse
        elif policy == "uniform-affine9-unsigned":
            if group.affine9 is None:
                raise ValueError("explicit affine9 preparation required")
            s = group.affine9
        elif policy == "uniform-symmetric9":
            s = group.uniform
        else:
            s = group.old if policy == "old-two-div-hybrid" else group.shared
        codes = s.codes
        centers = (
            np.zeros(s.steps.shape, np.int16)
            if policy == "uniform-symmetric9"
            else s.centers
        )
        if policy == "zero-point8-unsigned":
            codes = (codes.astype(np.int16) + 128).astype(np.uint8)
            centers = (centers - 128).astype(np.int16)
        sources.append(
            dict(
                codes=array_identity(codes),
                steps=array_identity(s.steps),
                centers=array_identity(centers),
            )
        )
    return sources
