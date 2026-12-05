"""Independent full-grid dots and signed-coefficient early inverse replay.

Reuses previously audited source/weight encoders. It imports neither the new
stripe adapter nor the column-scatter collector, and executes no digit splitter.
"""

import numpy as np
import torch

from array_evidence_audit import array_identity
from exact_dyadic_packing import encode_float_groups, normalize_integer
from one_sided_post_precision import encode_limit
from producer_exact_winograd import prepare_source, tile_major
from winograd_error_observer import restore_products
from winograd_precision_control import coefficients


def reference(patches, weights, bias=None):
    full = prepare_source(patches)
    refs = np.broadcast_to(full.exponents[None], (16, *full.exponents.shape))
    codes, exponents, _ = normalize_integer(full.codes, refs)
    floating, kernel = coefficients(full.grid.reconstructed().numpy(), weights)
    original_windows = tile_major(
        np.ldexp(
            full.windows.codes.numpy().astype(np.float64),
            np.repeat(full.windows.exponents.numpy(), 128, axis=1),
        ),
        len(patches),
    )
    windows, groups = codes.shape[1], exponents.shape[-1]
    result = {
        key: np.empty((len(patches), len(weights), 4, 4), np.float32)
        for key in ("retained-late", "group-inverse", "column-scatter")
    }
    partials, stripes = [], []
    work = dict(
        issued_vectors=0, prepared_digit_bank_bytes=0, integer_group_values_checked=0
    )
    a = ((1, 1, 1, 0), (0, 1, -1, -1))
    for panel in range(0, len(weights), 128):
        stop = min(panel + 128, len(weights))
        accumulated = None
        early = None
        spatial = np.empty((windows, stop - panel, 2, 2), np.float32)
        initialized = set()
        for k, first in enumerate(range(0, weights.shape[1], 256)):
            last = min(first + 256, weights.shape[1])
            left = codes[:, :, first:last]
            right = encode_limit(
                kernel[:, first:last, panel:stop].transpose(0, 2, 1), 127
            )
            dots = left.astype(np.float64) @ right.codes.transpose(0, 2, 1).astype(
                np.float64
            )
            assert (
                np.equal(dots, np.rint(dots)).all()
                and np.abs(dots).max(initial=0) < 2**31
            )
            dots = dots.astype(np.int32)
            values = (
                np.ldexp(dots.astype(np.float32), exponents[:, :, k, None])
                * right.steps[:, None]
            )
            accumulated = values.copy() if accumulated is None else accumulated + values
            group_spatial = restore_products(torch.from_numpy(values), 2).numpy()
            early = group_spatial if early is None else early + group_spatial
            grid = values.reshape(4, 4, windows, stop - panel)
            for j in range(4):
                for y, row in enumerate(a):
                    terms = [(i, s) for i, s in enumerate(row) if s]
                    i, sign = terms[0]
                    vertical = grid[i, j].copy() if sign == 1 else -grid[i, j]
                    for i, sign in terms[1:]:
                        vertical = (
                            np.add(vertical, grid[i, j])
                            if sign == 1
                            else np.subtract(vertical, grid[i, j])
                        )
                    for x, column in enumerate(a):
                        sign = column[j]
                        if not sign:
                            continue
                        if (y, x) not in initialized:
                            spatial[:, :, y, x] = vertical if sign == 1 else -vertical
                            initialized.add((y, x))
                        elif sign == 1:
                            spatial[:, :, y, x] += vertical
                        else:
                            spatial[:, :, y, x] -= vertical
            for plane in range(16):
                lo = left[plane] - 256 * ((left[plane] + 128) // 256)
                hi = (left[plane] + 128) // 256
                bank = bool(np.any(right.codes[plane]))
                issued = (
                    (
                        int(np.any(lo != 0, axis=-1).sum())
                        + int(np.any(hi != 0, axis=-1).sum())
                    )
                    if bank
                    else 0
                )
                low_rows = int(np.any(lo != 0, axis=-1).sum()) if bank else 0
                high_rows = int(np.any(hi != 0, axis=-1).sum()) if bank else 0
                cost = dict(
                    issued_vectors=issued,
                    prepared_digit_bank_bytes=32768 if bank else 0,
                    integer_group_values_checked=windows * (stop - panel),
                )
                for key in work:
                    work[key] += cost[key]
                partials.append(
                    dict(
                        plane=plane,
                        channel_start=first,
                        output_start=panel,
                        integer_output=array_identity(dots[plane]),
                        retired_output=array_identity(values[plane]),
                        weight_codes=array_identity(right.codes[plane]),
                        weight_steps=array_identity(right.steps[plane]),
                        digit_pair_vectors=[[low_rows, 0], [high_rows, 0]],
                        **cost
                    )
                )
            padded = ((last - first + 127) // 128) * 128
            code = codes[:, :, first : first + 256]
            exponent = exponents[:, :, k : k + 1]
            unavailable = None
            try:
                fc, fe = encode_float_groups(floating[:, :, first:last])
                fc = np.pad(fc, ((0, 0), (0, 0), (0, (-fc.shape[-1]) % 256)))
            except ValueError as error:
                if (
                    "exact FP32 vector exceeds the symmetric32639 codec domain"
                    not in str(error)
                ):
                    raise
                fc = fe = None
                unavailable = str(error)
            original = original_windows[:, first : first + padded]
            ref = full.exponents[:, k, None, None, None]
            aligned = np.ldexp(np.rint(np.ldexp(original, -ref)), ref)
            stripes.append(
                dict(
                    output_start=panel,
                    channel_start=first,
                    source_codes=array_identity(code),
                    source_exponents=array_identity(exponent),
                    source_values_changed_by_alignment=int(
                        np.count_nonzero(original != aligned)
                    ),
                    producer_codes=array_identity(
                        full.grid.codes[:, first : first + padded].numpy()
                    ),
                    producer_exponents=array_identity(
                        full.grid.exponents[
                            :, first // 128 : (first + padded) // 128
                        ].numpy()
                    ),
                    float_codes=None if fc is None else array_identity(fc),
                    float_exponents=None if fe is None else array_identity(fe),
                    float_supported=fc is not None,
                    float_unavailable_reason=unavailable,
                    matched_frontends=fc is not None
                    and np.array_equal(fc, code)
                    and np.array_equal(fe, exponent),
                )
            )
        result["retained-late"][:, panel:stop] = restore_products(
            torch.from_numpy(accumulated), 2
        ).numpy()
        result["group-inverse"][:, panel:stop] = early
        result["column-scatter"][:, panel:stop] = (
            spatial.reshape(2, 2, len(patches), stop - panel, 2, 2)
            .transpose(2, 3, 0, 4, 1, 5)
            .reshape(len(patches), stop - panel, 4, 4)
        )
    for value in result.values():
        if bias is not None:
            value += bias[None, :, None, None]
        assert np.isfinite(value).all()
    return result, partials, stripes, work
