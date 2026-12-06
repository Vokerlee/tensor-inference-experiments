"""Contained small FP4 codebooks with a common-base POT5 fallback.

Two current G32 range comparisons choose a codebook, without evaluating an
error score. This applies standard nearest-codebook geometry, not a new format
family. Selected source error is no larger than POT5 on identical inputs;
receiving and full-network quality remain separate questions.
"""

import numpy as np

from integer_microscale_source import base_exponents
from lowbit_extension import Encoding
from quarter_lattice_source import encode as carrier_encode, fp4_codes, round_shift
from shared_lattice_selection import encode as baseline_encode


POLICY = "range-fp4-pot5"


def encode(values, *, outputs, policy):
    if policy != POLICY:
        return baseline_encode(values, outputs=outputs, policy=policy)
    x = np.asarray(values)
    if (
        x.dtype != np.float32
        or x.ndim != 2
        or min(x.shape) < 1
        or not np.isfinite(x).all()
        or type(outputs) is not int
        or outputs < 1
    ):
        raise ValueError("finite FP32 rows and full output width required")
    rows, width = x.shape
    groups = (width + 255) // 256
    cells = np.pad(x, ((0, 0), (0, (-width) % 256))).reshape(rows, groups, 256)
    maximum = np.max(np.abs(cells), axis=-1)
    active = maximum > 0
    exponent = base_exponents(maximum)
    carrier = carrier_encode(cells, exponent).reshape(rows, groups, 8, 32)
    micro_maximum = np.abs(carrier).max(axis=-1)
    factors = np.where(
        micro_maximum <= 48, 1, np.where(micro_maximum <= 96, 2, 0)
    ).astype(np.int8)
    selected = factors != 0
    valid_microgroups = np.arange(groups * 8).reshape(1, groups, 8) * 32 < width
    fine_mask = active & (selected & valid_microgroups).any(axis=-1)
    codes = np.empty(carrier.shape, np.int8)
    if selected.any():
        codes[selected] = fp4_codes(carrier[selected], factors[selected])
    if (~selected).any():
        fallback = round_shift(carrier[~selected], 5).astype(np.int8)
        codes[~selected] = (8 * fallback.astype(np.int16)).astype(np.int8)
        wide = np.any((fallback < -8) | (fallback > 7), axis=-1)
        factors[~selected] = np.where(wide, 3, 0).astype(np.int8)

    # Proposed two-bit modes:0=POT5 values fitting signed4,1/2=FP4 factor,
    # 3=POT5 full5. Every mode decodes into the same signed8 fine base.
    # This is an inventory; physical packing is not implemented here.
    counts = dict(
        source_values=x.size,
        range_values=x.size,
        source_groups=active.size,
        active_groups=int(active.sum()),
        fine_groups=int(fine_mask.sum()),
        fine_encoder_values=0,
        coarse_encoder_values=0,
        total_encoder_values=x.size,
        virtual_sign_positions=0,
        virtual_sign_product_opportunities=0,
        proposed_source_layout_bytes=0,
        range_format_bit_decodes=x.size,
        reference_padded_range_format_bit_decodes=carrier.size,
        microgroup_range_values=x.size,
        microgroup_range_comparisons=0,
        selected_fp4_microgroups=0,
        selected_pot5_microgroups=0,
        selected_pot5_wide_microgroups=0,
        source_threshold_comparisons=0,
        integer_pot5_roundings=0,
        microgroup_mode_bytes=0,
        source_pot_bases=active.size,
        reference_padded_fp4_threshold_comparisons=3 * int(selected.sum()) * 32,
        reference_padded_pot5_roundings=int((~selected).sum()) * 32,
    )
    for g in range(groups):
        length = min(256, width - 256 * g)
        microgroups = (length + 31) // 32
        mode_bytes = (2 * microgroups + 7) // 8
        counts["microgroup_mode_bytes"] += rows * mode_bytes
        counts["proposed_source_layout_bytes"] += rows * (2 + mode_bytes)
        counts["microgroup_range_comparisons"] += 2 * rows * microgroups
        for micro in range(microgroups):
            valid = min(32, length - 32 * micro)
            mode = factors[:, g, micro]
            fine = (mode == 1) | (mode == 2)
            n = int(fine.sum())
            counts["selected_fp4_microgroups"] += n
            counts["selected_pot5_microgroups"] += rows - n
            counts["selected_pot5_wide_microgroups"] += int((mode == 3).sum())
            counts["fine_encoder_values"] += n * valid
            counts["coarse_encoder_values"] += (rows - n) * valid
            counts["source_threshold_comparisons"] += 3 * n * valid
            counts["integer_pot5_roundings"] += (rows - n) * valid
            bits = np.where(mode == 3, 5, 4)
            counts["proposed_source_layout_bytes"] += int(
                ((bits * valid + 7) // 8).sum()
            )
    return Encoding(
        codes.reshape(rows, groups, 256),
        exponent,
        fine_mask,
        counts,
    )
