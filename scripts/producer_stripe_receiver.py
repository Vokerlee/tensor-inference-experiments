"""Current producer-code products with retained and known early inverse controls.

The reference/diagnostic arrays deliberately exceed the proposed local state;
their Python allocations are not hardware footprints. Source quantization runs
once; every K stripe views that authoritative grid. No product selects a mode.
"""

from dataclasses import dataclass

import numpy as np
import torch

from array_evidence_audit import array_identity
from one_sided_post_precision import digit_product, encode_limit
from producer_grid import quantize
from producer_grid_stripes import prepare_stripe
from winograd_column_scatter import ColumnScatter, assemble_tiles
from winograd_error_observer import restore_products
from winograd_reference import transform_weights, transforms


@dataclass(frozen=True)
class Replay:
    outputs: dict
    partials: list
    stripes: list
    work: dict


def replay(patches, weight, bias=None, *, reference_case=None, reference_partials=None):
    if (
        patches.dtype != np.float32
        or weight.dtype != np.float32
        or patches.ndim != 4
        or patches.shape[-2:] != (6, 6)
        or weight.ndim != 4
        or weight.shape[-2:] != (3, 3)
        or patches.shape[1] != weight.shape[1]
    ):
        raise ValueError(
            "compatible FP32 frozen source patches and spatial weights required"
        )
    grid = quantize(torch.from_numpy(patches), group=128, spatial=1, bits=8)
    kernel = transform_weights(
        torch.from_numpy(weight), transforms(2, dtype=torch.float32)
    ).numpy()
    windows, groups = 4 * len(patches), (weight.shape[1] + 255) // 256
    outputs = {
        key: np.empty((len(patches), len(weight), 4, 4), np.float32)
        for key in ("retained-late", "group-inverse", "column-scatter")
    }
    prior = (
        {}
        if reference_partials is None
        else {
            (p["plane"], p["channel_start"], p["output_start"]): p
            for p in reference_partials
        }
    )
    partial_records, stripe_records = [], []
    work = dict(
        issued_vectors=0, prepared_digit_bank_bytes=0, integer_group_values_checked=0
    )
    for panel in range(0, len(weight), 128):
        stop = min(panel + 128, len(weight))
        late = np.empty((16, windows, stop - panel), np.float32)
        early = None
        scatter = ColumnScatter(groups=groups, windows=windows, outputs=stop - panel)
        for group, first in enumerate(range(0, weight.shape[1], 256)):
            last = min(first + 256, weight.shape[1])
            integer = prepare_stripe(grid, first)
            unavailable = None
            try:
                floating = prepare_stripe(grid, first, frontend="fp32")
            except ValueError as error:
                if (
                    "exact FP32 vector exceeds the symmetric32639 codec domain"
                    not in str(error)
                ):
                    raise
                floating, unavailable = None, str(error)
            same_codes = (
                floating is not None
                and np.array_equal(integer.codes, floating.codes)
                and np.array_equal(integer.exponents, floating.exponents)
            )
            stripe = dict(
                output_start=panel,
                channel_start=first,
                source_codes=array_identity(integer.codes),
                source_exponents=array_identity(integer.exponents),
                producer_codes=array_identity(integer.grid.codes.numpy()),
                producer_exponents=array_identity(integer.grid.exponents.numpy()),
                float_codes=(
                    None if floating is None else array_identity(floating.codes)
                ),
                float_exponents=(
                    None if floating is None else array_identity(floating.exponents)
                ),
                float_supported=floating is not None,
                float_unavailable_reason=unavailable,
                matched_frontends=same_codes,
                source_values_changed_by_alignment=integer.statistics["reconciliation"][
                    "source_values_changed_by_alignment"
                ],
            )
            stripe_records.append(stripe)
            if reference_case is not None:
                previous = reference_case["groups"][group]
                assert (
                    array_identity(integer.codes[:, :, : last - first])
                    == previous["source_codes"]
                )
                assert (
                    array_identity(integer.exponents[..., 0])
                    == previous["source_exponents"]
                )
            current = np.empty_like(late)  # Offline known full-inverse control.
            for column in range(4):
                for row in range(4):
                    plane = row * 4 + column
                    lhs = integer.codes[plane, :, : last - first]
                    rhs = encode_limit(
                        kernel[plane, first:last, panel:stop].T.copy(), 127
                    )
                    product, cost = digit_product(
                        lhs[None], rhs.codes.T[None], (32639, 127)
                    )
                    product = product[0]
                    value = np.ldexp(
                        product.astype(np.float32), integer.exponents[plane, :, 0, None]
                    )
                    value = value * rhs.steps[None]
                    if not np.isfinite(value).all():
                        raise ValueError("scaled coordinate exceeded finite FP32")
                    record = dict(
                        plane=plane,
                        channel_start=first,
                        output_start=panel,
                        integer_output=array_identity(product),
                        retired_output=array_identity(value),
                        weight_codes=array_identity(rhs.codes),
                        weight_steps=array_identity(rhs.steps),
                        **cost
                    )
                    if prior:
                        previous = prior[(plane, first, panel)]
                        assert record["integer_output"] == previous["integer_output"]
                        assert record["retired_output"] == previous["retired_output"]
                    partial_records.append(record)
                    for key in work:
                        work[key] += cost[key]
                    current[plane] = value
                    if group == 0:
                        late[plane] = value
                    else:
                        late[plane] += value
                scatter.push(
                    group,
                    column,
                    current.reshape(4, 4, windows, stop - panel)[:, column],
                )
            spatial = restore_products(torch.from_numpy(current), 2).numpy()
            early = spatial if early is None else early + spatial
        outputs["retained-late"][:, panel:stop] = restore_products(
            torch.from_numpy(late), 2
        ).numpy()
        outputs["group-inverse"][:, panel:stop] = early
        outputs["column-scatter"][:, panel:stop] = assemble_tiles(scatter.finish())
        assert scatter.scalar_additions == (28 * groups - 4) * windows * (stop - panel)
    for value in outputs.values():
        if bias is not None:
            value += bias[None, :, None, None]
        if not np.isfinite(value).all():
            raise ValueError("inverse exceeded finite FP32")
    if reference_case is not None:
        assert (
            array_identity(outputs["retained-late"])
            == reference_case["output_identity"]
        )
        for key in ("issued_vectors", "prepared_digit_bank_bytes"):
            assert work[key] == sum(g[key] for g in reference_case["groups"])
    if prior:
        assert len(partial_records) == len(prior)
    return Replay(outputs, partial_records, stripe_records, work)
