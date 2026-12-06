"""Matched post-A8/W8 products with historical and known early inverses.

Every candidate executes its own products for OFFLINE evaluation. Neither
products nor the exact-rational encoder diagnostic are a deployed controller.
Shared historical encoding/digit execution is explicit; early inverse is known.
"""

from fractions import Fraction

import numpy as np
import torch

from array_evidence_audit import array_identity
from raw_winograd_frontends import encode_source
from winograd_column_scatter import ColumnScatter, assemble_tiles
from winograd_error_observer import restore_products
from winograd_precision_control import digit_product, encode


def evaluate(source, weights, bias=None, *, reciprocal=False, retire=None):
    """Optionally expose read-only scaled group products to an offline checker.

    The tap performs no extra product and cannot select or alter execution.
    Default historical and scatter outputs retain their existing contract.
    """
    if (
        source.dtype != np.float32
        or weights.dtype != np.float32
        or source.ndim != 3
        or weights.ndim != 3
        or source.shape[0] != 16
        or weights.shape[0] != 16
        or source.shape[2] != weights.shape[1]
        or source.shape[1] % 4
    ):
        raise ValueError("FP32 F2 plane matrices with four-subtile rows required")
    groups = []
    accumulated = None
    collector = ColumnScatter(
        groups=(source.shape[2] + 255) // 256,
        windows=source.shape[1],
        outputs=weights.shape[2],
    )
    for k, start in enumerate(range(0, source.shape[2], 256)):
        values = source[:, :, start : start + 256]
        left, changed = encode_source(values, reciprocal=reciprocal)
        right = encode(weights[:, start : start + 256].transpose(0, 2, 1), 8)
        integer, work = digit_product(left.codes, right.codes.transpose(0, 2, 1))
        partial = integer.astype(np.float32) * left.steps[:, :, None]
        partial = partial * right.steps[:, None, :]
        if retire is not None:
            readonly = partial.view()
            readonly.flags.writeable = False
            retire(k, readonly)
        accumulated = partial if accumulated is None else accumulated + partial
        for column in range(4):
            collector.push(
                k, column, partial.reshape(4, 4, *partial.shape[1:])[:, column]
            )
        correct_div = correct_rc = 0
        if reciprocal and changed:
            division, _ = encode_source(values)
            for p, m, c in np.argwhere(left.codes != division.codes):
                truth = round(
                    Fraction(float(values[p, m, c])) / Fraction(float(left.steps[p, m]))
                )
                correct_div += int(division.codes[p, m, c] == truth)
                correct_rc += int(left.codes[p, m, c] == truth)
        rows = values.shape[0] * values.shape[1]
        groups.append(
            dict(
                channel_start=start,
                source_codes=array_identity(left.codes),
                weight_codes=array_identity(right.codes.transpose(0, 2, 1)),
                source_steps=array_identity(left.steps),
                weight_steps=array_identity(right.steps),
                **work,
                source_range_rows=rows,
                source_abs_values=int(values.size),
                source_maximum_comparisons=int(values.size - rows),
                source_containing_scale_rows=rows,
                encoding_operation=(
                    "fp32-reciprocal-multiply-rne" if reciprocal else "fp32-divide-rne"
                ),
                declared_encoding_scalar_reciprocals=rows if reciprocal else 0,
                declared_encoding_scalar_multiplies=(
                    int(values.size) if reciprocal else 0
                ),
                declared_encoding_scalar_divisions=(
                    0 if reciprocal else int(values.size)
                ),
                source_codes_different_from_division=changed,
                changed_codes_division_matches_exact_ratio=correct_div,
                changed_codes_reciprocal_matches_exact_ratio=correct_rc,
                integer_product_identity=array_identity(integer),
            )
        )
    outputs = dict(
        late=restore_products(torch.from_numpy(accumulated), 2).numpy(),
        scatter=assemble_tiles(collector.finish()),
    )
    for value in outputs.values():
        if bias is not None:
            value += bias[None, :, None, None]
        assert np.isfinite(value).all()
    return (
        outputs,
        groups,
        dict(
            early_inverse_logical_scalar_additions=collector.scalar_additions,
            early_inverse_vector_additions=collector.scalar_additions
            // weights.shape[2],
            early_inverse_padded128_lane_additions=collector.scalar_additions
            // weights.shape[2]
            * ((weights.shape[2] + 127) // 128)
            * 128,
        ),
    )
