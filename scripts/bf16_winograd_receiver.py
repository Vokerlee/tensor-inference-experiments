"""Bounded K128/N128 BF16 operand controls on common 6x6 input patches.

F2/F4 and known one-axis transforms share a 4x4 output region. CPU FP32 GEMM
on BF16-exact operands is a numerical oracle, not the target accumulator graph.
Coordinate sums, inverse workspace and weights are accounted separately; this
materialized control does not claim a six-plane physical schedule.
"""

from dataclasses import dataclass

import numpy as np
import torch

from array_evidence_audit import array_identity
from producer_batch_receiver import Replay
from winograd_error_observer import restore_products, subtile_inputs
from winograd_one_axis import inverse_outputs as one_inverse
from winograd_one_axis import transform_inputs as one_inputs
from winograd_one_axis import transform_weights as one_weights
from winograd_reference import transform_weights, transforms

METHODS = ("f2", "f4", "one-axis")
PEAK_FIELDS = frozenset(
    (
        "retained_plane_bytes",
        "main_planes",
        "prepared_bank_payload_bytes",
        "peak_coordinate_accumulator_bytes",
        "peak_spatial_result_bytes",
        "peak_inverse_intermediate_bytes",
        "peak_oracle_coordinate_product_bytes",
        "peak_transformed_source_bytes",
        "peak_oracle_lhs_bytes",
        "peak_oracle_rhs_bytes",
    )
)


@dataclass(frozen=True)
class Prepared:
    channels: int
    outputs: int
    coefficients: torch.Tensor
    bias: np.ndarray | None
    method: str


def _bf16_values(values):
    return (
        isinstance(values, np.ndarray)
        and values.dtype == np.float32
        and np.isfinite(values).all()
        and not np.any(values.view(np.uint32) & np.uint32(65535))
    )


@torch.inference_mode()
def prepare(weight, bias=None, *, method="f4", axis="row", shared_weights=True):
    if (
        method not in METHODS
        or axis not in ("row", "column")
        or shared_weights is not True
        or not _bf16_values(weight)
        or weight.ndim != 4
        or min(weight.shape) < 1
        or weight.shape[-2:] != (3, 3)
        or (
            bias is not None
            and (not _bf16_values(bias) or bias.shape != (len(weight),))
        )
    ):
        raise ValueError(
            "finite BF16-exact dense weights/bias and known method required"
        )
    kernel = torch.from_numpy(weight)
    coefficients = (
        one_weights(kernel)
        if method == "one-axis"
        else transform_weights(kernel, transforms(int(method[-1]), dtype=torch.float32))
    ).bfloat16()
    if not torch.isfinite(coefficients).all():
        raise ValueError("transformed weights exceed finite BF16")
    return Prepared(
        weight.shape[1],
        len(weight),
        coefficients,
        None if bias is None else bias.copy(),
        method,
    )


@torch.inference_mode()
def replay(patches, prepared, *, mode="bf16", precombine=False, forced_flags=None):
    if (
        not isinstance(prepared, Prepared)
        or mode != "bf16"
        or precombine
        or forced_flags is not None
        or not _bf16_values(patches)
        or patches.ndim != 4
        or min(patches.shape) < 1
        or patches.shape[1:] != (prepared.channels, 6, 6)
    ):
        raise ValueError(
            "matching finite BF16-exact patches and unquantized BF16 policy required"
        )
    source_tensor = torch.from_numpy(patches)
    if prepared.method == "one-axis":
        selected = torch.cat(
            [
                source_tensor[:, :, y : y + 4, x : x + 3]
                for y in (0, 2)
                for x in range(4)
            ]
        )
        source = one_inputs(selected).bfloat16()
        window_factor, area, extent = 8, 2, 4
    else:
        tile = int(prepared.method[-1])
        source = subtile_inputs(source_tensor, tile).bfloat16()
        window_factor, area, extent = (4 if tile == 2 else 1), tile**2, tile + 2
    if not torch.isfinite(source).all():
        raise ValueError("transformed source exceeds finite BF16")
    planes, windows, reduction = source.shape
    work = dict(
        issued_vectors=0,
        fixed_return_vectors=0,
        software_float32_matmul_calls=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
        valid_macs=0,
        valid_lhs_bytes=0,
        programmed_weight_payload_bytes=0,
        programmed_weight_fixed_panel_bytes=0,
        weight_contexts=0,
        scalar_partial_additions=0,
        scalar_zero_synthesis=0,
        retained_plane_bytes=0,
        peak_coordinate_accumulator_bytes=0,
        peak_spatial_result_bytes=0,
        peak_inverse_intermediate_bytes=0,
        peak_oracle_coordinate_product_bytes=0,
        peak_oracle_lhs_bytes=0,
        peak_oracle_rhs_bytes=0,
        peak_transformed_source_bytes=source.numel() * 2,
        main_planes=planes + area,
        prepared_bank_payload_bytes=prepared.coefficients.numel() * 2,
        source_transform_input_values=patches.size,
        transformed_source_values=source.numel(),
        inverse_regions=0,
        inverse_transformed_values=0,
        policy_matrix_products=0,
    )
    statistics = []
    for first in range(0, reduction, 128):
        part = source[:, :, first : first + 128]
        statistics.append(
            dict(
                channel_start=first,
                source_identity=array_identity(part.float().numpy()),
                source_coordinate_active=torch.any(part != 0, dim=-1).tolist(),
                panels=[],
            )
        )
    output = np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
    for panel in range(0, prepared.outputs, 128):
        n = min(128, prepared.outputs - panel)
        accumulated = torch.empty((planes, windows, n), dtype=torch.float32)
        live = torch.zeros((planes, windows), dtype=torch.bool)
        for group, first in enumerate(range(0, reduction, 128)):
            k = min(128, reduction - first)
            record = dict(
                panel_start=panel,
                weight_coordinate_active=[],
                issued_vectors_by_plane=[],
            )
            statistics[group]["panels"].append(record)
            for plane in range(planes):
                lhs = source[plane, :, first : first + k]
                rhs = prepared.coefficients[plane, first : first + k, panel : panel + n]
                supported = torch.any(lhs != 0, dim=-1)
                weight_active = bool(torch.any(rhs != 0))
                work["zero_coordinate_rows"] += int((~supported).sum())
                if not weight_active:
                    work["zero_weight_coordinate_rows"] += int(supported.sum())
                    supported[:] = False
                rows = torch.nonzero(supported).flatten()
                record["weight_coordinate_active"].append(weight_active)
                record["issued_vectors_by_plane"].append(len(rows))
                if not len(rows):
                    continue
                a, b = lhs[rows].float(), rhs.float()
                partial = a @ b
                previous = live[plane, rows]
                target = accumulated[plane, rows]
                target[~previous] = partial[~previous]
                target[previous] += partial[previous]
                accumulated[plane, rows] = target
                live[plane, rows] = True
                work["scalar_partial_additions"] += int(previous.sum()) * n
                work["issued_vectors"] += len(rows)
                work["software_float32_matmul_calls"] += 1
                work["valid_macs"] += len(rows) * k * n
                work["valid_lhs_bytes"] += len(rows) * k * 2
                work["programmed_weight_payload_bytes"] += k * n * 2
                work["programmed_weight_fixed_panel_bytes"] += 128 * 128 * 2
                work["weight_contexts"] += 1
                for field, value in (
                    ("peak_oracle_coordinate_product_bytes", partial.numel() * 4),
                    ("peak_oracle_lhs_bytes", a.numel() * 4),
                    ("peak_oracle_rhs_bytes", b.numel() * 4),
                ):
                    work[field] = max(work[field], value)
        missing = ~live
        accumulated[missing] = 0
        work["scalar_zero_synthesis"] += int(missing.sum()) * n
        if prepared.method == "one-axis":
            pieces = one_inverse(accumulated)
            spatial = (
                pieces.reshape(2, 4, len(patches), n, 2, 1)
                .permute(2, 3, 0, 4, 1, 5)
                .reshape(len(patches), n, 4, 4)
            )
            inverse_intermediate = pieces.numel() * 4
        else:
            spatial = restore_products(accumulated, int(prepared.method[-1]))
            inverse_intermediate = windows * n * int(prepared.method[-1]) * extent * 4
        if prepared.bias is not None:
            spatial += torch.from_numpy(prepared.bias[panel : panel + n])[
                None, :, None, None
            ]
        if not torch.isfinite(spatial).all():
            raise ValueError("inverse/accumulation exceeded finite FP32")
        output[:, panel : panel + n] = spatial.numpy()
        sizes = dict(
            peak_coordinate_accumulator_bytes=accumulated.numel() * 4,
            peak_spatial_result_bytes=spatial.numel() * 4,
            peak_inverse_intermediate_bytes=inverse_intermediate,
            retained_plane_bytes=accumulated.numel() * 4 + spatial.numel() * 4,
        )
        for field, value in sizes.items():
            work[field] = max(work[field], value)
        work["inverse_regions"] += len(patches) * n
        work["inverse_transformed_values"] += planes * windows * n
    assert windows == window_factor * len(patches)
    work.update(
        fixed_return_vectors=work["issued_vectors"],
        padded_argument_bytes=256 * work["issued_vectors"],
        fixed_fp32_return_bytes=512 * work["issued_vectors"],
        padded_product_slots=128 * 128 * work["issued_vectors"],
    )
    return Replay(output, [], work, tuple(statistics))
