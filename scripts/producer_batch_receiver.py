"""CPU batch oracle for the existing producer/early-inverse numerical contract.

Source preparation, prepared banks and M-row products are materialized numerical
workspace. The hardware reference still has per-row retirement and its paid
finite source/weight/result arenas; software batching supplies no free buffers.
"""

from dataclasses import dataclass

import numpy as np
import torch

from array_evidence_audit import array_identity
from one_sided_post_precision import encode_limit
from producer_batch_dots import products
from producer_grid_stripes import prepare_stripe
from winograd_column_scatter import ColumnScatter, assemble_tiles
from winograd_reference import transform_weights, transforms


@dataclass(frozen=True)
class Prepared:
    channels: int
    outputs: int
    banks: dict
    bias: np.ndarray | None


@dataclass(frozen=True)
class Replay:
    output: np.ndarray
    partials: list
    work: dict
    source_statistics: tuple = ()


@torch.inference_mode()
def prepare(weight, bias=None):
    if (
        weight.dtype != np.float32
        or weight.ndim != 4
        or min(weight.shape) < 1
        or weight.shape[-2:] != (3, 3)
        or not np.isfinite(weight).all()
        or (
            bias is not None
            and (
                bias.dtype != np.float32
                or bias.shape != (len(weight),)
                or not np.isfinite(bias).all()
            )
        )
    ):
        raise ValueError("finite FP32 dense3x3 weights and matching bias required")
    kernel = transform_weights(
        torch.from_numpy(weight), transforms(2, dtype=torch.float32)
    ).numpy()
    banks = {}
    for panel in range(0, len(weight), 128):
        for first in range(0, weight.shape[1], 256):
            for plane in range(16):
                encoded = encode_limit(
                    kernel[plane, first : first + 256, panel : panel + 128].T.copy(),
                    127,
                )
                encoded.codes.flags.writeable = encoded.steps.flags.writeable = False
                banks[panel, first, plane] = encoded
    saved_bias = None if bias is None else bias.copy()
    if saved_bias is not None:
        saved_bias.flags.writeable = False
    return Prepared(weight.shape[1], len(weight), banks, saved_bias)


@torch.inference_mode()
def replay(grid, prepared, *, record_partials=True, source_prepare=prepare_stripe):
    if (
        grid.shape[1] != prepared.channels
        or type(record_partials) is not bool
        or not callable(source_prepare)
    ):
        raise ValueError("prepared bank must match the source channel count")
    regions, channels = grid.shape[:2]
    windows, groups = 4 * regions, (channels + 255) // 256
    output = np.empty((regions, prepared.outputs, 4, 4), np.float32)
    records = []
    source_statistics = []
    work = dict(
        low_vectors=0,
        high_vectors=0,
        issued_vectors=0,
        software_integer_matmul_calls=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
        merged_coordinate_vectors=0,
        paired_merge_scalar_additions=0,
        scalar_inverse_additions=0,
        peak_oracle_lhs_bytes=0,
        peak_oracle_rhs_bytes=0,
        peak_oracle_column_product_bytes=0,
        peak_oracle_six_plane_bytes=0,
        prepared_bank_payload_bytes=sum(
            b.codes.nbytes + b.steps.nbytes for b in prepared.banks.values()
        ),
    )
    for panel in range(0, prepared.outputs, 128):
        outputs = min(128, prepared.outputs - panel)
        scatter = ColumnScatter(groups=groups, windows=windows, outputs=outputs)
        work["peak_oracle_six_plane_bytes"] = max(
            work["peak_oracle_six_plane_bytes"],
            scatter.output.nbytes + scatter.vertical.nbytes,
        )
        for group, first in enumerate(range(0, channels, 256)):
            stripe = source_prepare(grid, first)
            k = stripe.channels
            observed = dict(
                channel_start=first, channels=k, statistics=stripe.statistics
            )
            if panel == 0:
                source_statistics.append(observed)
            else:
                assert (
                    observed == source_statistics[group]
                ), "source preparation changed across output panels"
            for column in range(4):
                values = np.empty((4, windows, outputs), np.float32)
                work["peak_oracle_column_product_bytes"] = max(
                    work["peak_oracle_column_product_bytes"], values.nbytes
                )
                for coordinate in range(4):
                    plane = 4 * coordinate + column
                    bank = prepared.banks[panel, first, plane]
                    codes = stripe.codes[plane, :, :k]
                    exponents = stripe.exponents[plane, :, 0]
                    result = products(codes, exponents, bank.codes, bank.steps)
                    values[coordinate] = result.retired
                    for key, value in result.work.items():
                        if key == "peak_oracle_lhs_bytes":
                            work[key] = max(work[key], value)
                        elif key == "oracle_padded_rhs_bytes":
                            work["peak_oracle_rhs_bytes"] = max(
                                work["peak_oracle_rhs_bytes"], value
                            )
                        else:
                            work[key] += value
                    if record_partials:
                        records.append(
                            dict(
                                plane=plane,
                                channel_start=first,
                                output_start=panel,
                                integer_output=array_identity(result.integer),
                                retired_output=array_identity(result.retired),
                                source_codes=array_identity(codes),
                                source_exponents=array_identity(exponents),
                                weight_codes=array_identity(bank.codes),
                                weight_steps=array_identity(bank.steps),
                                presence_histogram=np.bincount(
                                    result.presence, minlength=4
                                ).tolist(),
                                issued_vectors=result.work["issued_vectors"],
                            )
                        )
                scatter.push(group, column, values)
        result = assemble_tiles(scatter.finish())
        if prepared.bias is not None:
            result += prepared.bias[None, panel : panel + outputs, None, None]
        output[:, panel : panel + outputs] = result
        work["scalar_inverse_additions"] += scatter.scalar_additions
    if not np.isfinite(output).all():
        raise ArithmeticError("batched inverse exceeded finite FP32")
    return Replay(output, records, work, tuple(source_statistics))
