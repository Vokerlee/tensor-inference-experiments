"""Integer source-error proxy/certificate, not a receiving-error guarantee.

For u=x/beta, r=RNE(u), h=u-r, |h|<=1/2. For integer candidate vectors a,b,
D=||u-a||²-||u-b||² differs from D0=||r-a||²-||r-b||² by at most sum|a-b|.
This standard rounding/triangle bound enables a conservative source-only gate.
All three source encodings and small-integer score work are charged explicitly.
"""

import numpy as np

from integer_microscale_source import POLICY as FP4_POLICY, encode as fp4_encode
from lowbit_extension import Encoding


PROXY = "lattice-proxy"
CERTIFIED = "lattice-certified"


def decision(reference, first, second, *, certified):
    """Integer residual square sums and a rounding-uncertainty L1 margin."""
    r, a, b = (
        np.asarray(value, dtype=np.int64) for value in (reference, first, second)
    )
    delta = (np.square(r - a) - np.square(r - b)).sum(axis=-1)
    margin = np.abs(a - b).sum(axis=-1)
    return delta + (margin if certified else 0) < 0, delta, margin


def encode(values, *, outputs, policy):
    if policy not in (PROXY, CERTIFIED):
        return fp4_encode(values, outputs=outputs, policy=policy)
    x = np.asarray(values)
    candidate = fp4_encode(x, outputs=outputs, policy=FP4_POLICY)
    rows, width = x.shape
    cells = np.pad(x, ((0, 0), (0, (-width) % 256))).reshape(rows, -1, 256)
    active = np.any(cells != 0, axis=-1)
    e = candidate.exponents
    e5 = np.where(active, e + 3, 0).astype(np.int16)
    # Direct original-source rounding, not coarse codes derived from rounded r.
    q5 = np.rint(np.ldexp(cells.astype(np.float64), -e5[..., None])).astype(np.int8)
    r = np.rint(np.ldexp(cells.astype(np.float64), -e[..., None])).astype(np.int16)
    return select_encoding(x, candidate, q5, r, e5, policy=policy)


def select_encoding(x, candidate, q5, r, e5, *, policy):
    """Shared decision, layout and score ledger for identical source candidates."""
    rows, width = x.shape
    e = candidate.exponents
    b = 8 * q5.astype(np.int16)
    a = candidate.codes.astype(np.int16)
    if np.any(np.abs(q5.astype(np.int16)) > 15) or np.any(np.abs(r) > 120):
        raise ArithmeticError("shared source lattice exceeded its declared range")
    if np.any(np.abs(r - a) > 20) or np.any(np.abs(r - b) > 4):
        raise ArithmeticError("small residual-square ROM bounds exceeded")
    chosen, _, _ = decision(r, a, b, certified=policy == CERTIFIED)
    codes = np.where(chosen[..., None], candidate.codes, q5).astype(np.int8)
    exponents = np.where(chosen, e, e5).astype(np.int16)
    layout, extensions = 0, 0
    for g in range(e.shape[1]):
        k = min(256, width - 256 * g)
        degree = np.count_nonzero((q5[:, g, :k] < -8) | (q5[:, g, :k] > 7), axis=-1)
        five_bytes = (4 * k + 7) // 8 + 3 + np.minimum(degree, (k + 7) // 8)
        four_bytes = (4 * k + 7) // 8 + (4 * ((k + 31) // 32) + 7) // 8 + 2
        layout += int(np.where(chosen[:, g], four_bytes, five_bytes).sum()) + rows
        extensions += int(degree[~chosen[:, g]].sum())
    counts = dict(candidate.counts)
    counts.update(
        fine_groups=int(chosen.sum()),
        coarse_encoder_values=2 * x.size,
        total_encoder_values=3 * x.size,
        selected_fp4_groups=int(chosen.sum()),
        selected_pot5_groups=int((~chosen).sum()),
        selected_pot5_extension_values=extensions,
        extra_fine_reference_values=x.size,
        direct_pot5_encoder_values=x.size,
        selector_integer_residual_subtractions=2 * x.size,
        selector_small_square_lookups=2 * x.size,
        selector_integer_absolute_differences=x.size,
        selector_integer_reduction_additions=3 * (x.size - e.size),
        selector_group_comparisons=e.size,
        source_mode_bytes=e.size,
        reference_padded_score_values=candidate.codes.size,
        proposed_source_layout_bytes=layout,
    )
    return Encoding(codes, exponents, chosen, counts)
