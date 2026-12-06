"""Current E2M1 microgroups folded into one INT8 K256 operand when exact.

Scale absorption is established arithmetic (private I004 and canonical Kang
2026). This tests its live-activation use, not a novel identity. The containing
POT scale is an explicit research baseline, NOT the complete OCP MXFP4 recipe.
Only source codes/exponents choose the mode; no receiving product is observed.
"""

import numpy as np
import torch

from activation_policies import selection
from lowbit_extension import Encoding, encode as direct_encode, exponents
from linear_source5 import encode as linear_encode


POLICIES = ("f4g256", "f4g32-fallback8")


def fp4(values, size):
    """Use the engine's existing E2M1 ties-to-even codebook, explicit POT steps."""
    rows = values.reshape(-1, size)
    maximum = np.max(np.abs(rows.astype(np.float64)), axis=-1)
    fraction, exponent = np.frexp(maximum / 6)
    exponent -= fraction == 0.5
    exponent = np.where(maximum > 0, exponent, 0).astype(np.int16)
    if np.any((maximum > 0) & ((exponent < -125) | (exponent > 125))):
        raise ValueError(
            "FP4 reference requires normal finite reconstructed FP32 values"
        )
    active = maximum > 0
    codes = np.zeros(rows.shape, np.int8)
    if active.any():
        scale = np.ldexp(np.ones(active.sum(), np.float32), exponent[active])
        reconstructed = selection.quantize_e2m1(
            torch.from_numpy(rows[active]),
            size,
            scale=torch.from_numpy(scale[:, None, None]),
        ).numpy()
        q = np.rint(
            np.ldexp(reconstructed.astype(np.float64), 1 - exponent[active, None])
        )
        assert np.isin(q, [-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12]).all()
        codes[active] = q.astype(np.int8)
    return codes, exponent - 1, maximum


def fold(codes, exponents):
    """Exact signed-lane guard; zero microgroups do not constrain the anchor."""
    q, e = np.asarray(codes), np.asarray(exponents)
    if (
        q.dtype != np.int8
        or q.ndim != 4
        or q.shape[-2:] != (8, 32)
        or e.shape != q.shape[:-1]
        or e.dtype != np.int16
    ):
        raise ValueError(
            "signed8 rows/K-groups/eight microgroups32 and int16 exponents required"
        )
    active = np.any(q != 0, axis=-1)
    anchor = np.where(active, e, 32767).min(axis=-1)
    anchor = np.where(active.any(axis=-1), anchor, 0).astype(np.int16)
    shifts = np.where(active, e.astype(np.int32) - anchor[..., None], 0)
    bounded = np.minimum(shifts, 7)
    positive = np.maximum(q, 0).max(axis=-1).astype(np.int16)
    negative = np.maximum(-q.astype(np.int16), 0).max(axis=-1)
    # Clipping the shift is safe only together with the explicit <=7 guard.
    fits = (
        (~active)
        | (
            (shifts <= 7)
            & (positive <= (127 >> bounded))
            & (negative <= (128 >> bounded))
        )
    ).all(axis=-1)
    expanded = np.zeros(q.shape, np.int8)
    if fits.any():
        expanded[fits] = (q[fits].astype(np.int16) << shifts[fits, :, None]).astype(
            np.int8
        )
    return expanded.reshape(*q.shape[:2], 256), anchor, fits, shifts


def encode(values, *, outputs, policy):
    if policy == "linear5":
        return linear_encode(values, outputs=outputs, policy=policy)
    if policy.startswith("uniform"):
        return direct_encode(values, outputs=outputs, policy=policy)
    x = np.asarray(values)
    if (
        x.dtype != np.float32
        or x.ndim != 2
        or min(x.shape) < 1
        or not np.isfinite(x).all()
        or policy not in POLICIES
        or type(outputs) is not int
        or outputs < 1
    ):
        raise ValueError(
            "finite FP32 rows, full output width and a known FP4 policy required"
        )
    rows, width = x.shape
    cells = np.pad(x, ((0, 0), (0, (-width) % 256))).reshape(rows, -1, 256)
    size = 256 if policy == "f4g256" else 32
    q, e, maximum = fp4(cells, size)
    source_active = np.any(cells != 0, axis=-1)
    if size == 256:
        codes, step = q.reshape(cells.shape), e.reshape(cells.shape[:-1])
        fits = np.ones(cells.shape[:-1], bool)
        offsets = np.zeros((*fits.shape, 1), np.int32)
    else:
        q = q.reshape(*cells.shape[:2], 8, 32)
        e = e.reshape(*cells.shape[:2], 8)
        codes, step, fits, offsets = fold(q, e)
    fallback = source_active & ~fits
    fallback_values = 0
    layout_bytes = 0
    for g in range(cells.shape[1]):
        k = min(256, width - g * 256)
        rejected = np.flatnonzero(fallback[:, g])
        if len(rejected):
            original = cells[rejected, g, :k]
            # Reuse observed microgroup maxima; no second range scan is needed.
            group_maximum = maximum.reshape(*cells.shape[:2], -1)[rejected, g].max(
                axis=-1
            )
            exponent8 = exponents(group_maximum, 8)
            codes[rejected, g, :k] = np.rint(
                np.ldexp(original.astype(np.float64), -exponent8[:, None])
            ).astype(np.int8)
            step[rejected, g] = exponent8
            fallback_values += original.size
        if size == 256:
            layout_bytes += rows * ((4 * k + 7) // 8 + 2)
        else:
            # Proposed layout only: I16 anchor, mode, 2/3-bit microgroup shifts,
            # packed E2M1 codes; fallback uses dense8 and the same I16/mode.
            microgroups = (k + 31) // 32
            offset_bits = np.where(offsets[:, g].max(axis=-1) <= 3, 2, 3)
            fine_lengths = (4 * k + 7) // 8 + 3 + (offset_bits * microgroups + 7) // 8
            layout_bytes += int(np.where(fallback[:, g], k + 3, fine_lengths).sum())
    chosen = source_active & fits
    counts = dict(
        source_values=x.size,
        range_values=x.size,
        source_groups=source_active.size,
        active_groups=int(source_active.sum()),
        fine_groups=int(chosen.sum()),
        fine_encoder_values=x.size,
        coarse_encoder_values=fallback_values,
        total_encoder_values=x.size + fallback_values,
        fp4_microgroups=maximum.size,
        reference_fp4_quantizer_padded_values=int(np.count_nonzero(maximum)) * size,
        embedded_fp4_groups=int(chosen.sum()),
        fallback8_groups=int(fallback.sum()),
        embedding_shift_values=(
            sum(
                int(chosen[:, g].sum()) * min(256, width - 256 * g)
                for g in range(cells.shape[1])
            )
            if size == 32
            else 0
        ),
        virtual_sign_positions=0,
        virtual_sign_product_opportunities=0,
        proposed_source_layout_bytes=layout_bytes,
    )
    return Encoding(codes, step, chosen, counts)
