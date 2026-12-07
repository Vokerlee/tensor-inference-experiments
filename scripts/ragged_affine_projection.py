"""Experiment-side K256/N128 projections with explicit valid-lane mean semantics.

Weight grids are prepared without activation data. Zero K/N padding is charged;
CUDA M padding is a host-kernel constraint, not required hardware row work.
Output remains FP32 until the model adapter explicitly stores its native dtype.
"""

from dataclasses import dataclass
import hashlib
from math import ceil
import struct

import numpy as np
import torch

from bounded_projection_refinement import weight_bank
from cuda_affine_group import prepare, product as affine_product
from floating_mean_bypass import (
    FloatingSource,
    encode as padded_mean_source,
    product as mean_product,
)
from fp32_affine_range import encode as encode_fp32
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9


@dataclass(frozen=True)
class Weights:
    groups: tuple
    reduction: int
    columns: int
    bias: np.ndarray | None
    grid_sha256: str


def prepare_weights(values, bias=None):
    if (
        values.dtype != np.float32
        or values.ndim != 2
        or min(values.shape) < 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("finite FP32 N/K weights required")
    n, k = values.shape
    if bias is not None and (
        bias.dtype != np.float32 or bias.shape != (n,) or not np.isfinite(bias).all()
    ):
        raise ValueError("optional finite FP32 N bias required")
    groups = []
    checksum = hashlib.sha256(struct.pack("<II", n, k))
    for first_k in range(0, k, 256):
        panels = []
        valid_k = min(256, k - first_k)
        for first_n in range(0, n, 128):
            valid_n = min(128, n - first_n)
            padded = np.zeros((128, 256), np.float32)
            padded[:valid_n, :valid_k] = values[
                first_n : first_n + valid_n, first_k : first_k + valid_k
            ]
            bank, scales = weight_bank(padded)
            panels.append((bank[0], scales))
            checksum.update(np.ascontiguousarray(bank).tobytes())
            checksum.update(scales.tobytes())
        groups.append(tuple(panels))
    return Weights(
        tuple(groups),
        k,
        n,
        bias.copy() if bias is not None else None,
        checksum.hexdigest(),
    )


def valid_mean_source(values, source, valid_k, *, device):
    if (
        type(valid_k) is not int
        or not 1 <= valid_k <= 256
        or np.any(values[..., valid_k:] != 0)
    ):
        raise ValueError(
            "declared valid K1..256 prefix and exact zero padding required"
        )
    inverse = np.float32(1 / valid_k)  # Shape constant, not an activation-fitted value.
    mean = values[..., :valid_k].sum(-1, dtype=np.float32) * inverse
    code_mean = (
        source.codes[..., :valid_k].sum(-1, dtype=np.int32).astype(np.float32) * inverse
    )
    if source.mode == "zero-point9-unsigned":
        code_mean -= np.float32(128)
    offset = mean - code_mean * source.steps
    return FloatingSource(prepare(source, device=device), offset)


@torch.inference_mode()
def project(
    values, weights, *, bits, arithmetic="reference", mean="none", receiver=None
):
    if (
        values.ndim != 2
        or min(values.shape) < 1
        or values.shape[1] != weights.reduction
        or values.dtype not in (torch.float32, torch.bfloat16)
        or values.device.type not in ("cpu", "cuda")
        or bits not in (None, 8, 9)
        or arithmetic not in ("reference", "fp32")
        or mean not in ("none", "padded", "valid")
        or (bits is None and (arithmetic != "reference" or mean != "none"))
        or (receiver is not None and bits != 9)
    ):
        raise ValueError(
            "matching M/K FP32/BF16 inputs and declared source path required"
        )
    inputs = values.detach().float().cpu().numpy()
    if not np.isfinite(inputs).all():
        raise ValueError("finite source required")
    rows = len(inputs)
    panels = ceil(weights.columns / 128)
    output = torch.zeros(
        (rows, panels * 128), device=values.device, dtype=torch.float32
    )
    source_hash, offset_hash = hashlib.sha256(), hashlib.sha256()
    low_calls = high_calls = executed_rows = prepared_rows = 0
    observer_work = {}
    for first_m in range(0, rows, 128):
        valid_m = min(128, rows - first_m)
        host_m = (
            max(32, ceil(valid_m / 16) * 16)
            if values.device.type == "cuda"
            else valid_m
        )
        for group, banks in enumerate(weights.groups):
            valid_k = min(256, weights.reduction - group * 256)
            chunk = np.zeros((1, host_m, 256), np.float32)
            chunk[0, :valid_m, :valid_k] = inputs[
                first_m : first_m + valid_m, group * 256 : group * 256 + valid_k
            ]
            prepared_rows += host_m
            if bits is None:
                prepared = torch.from_numpy(chunk[0]).to(values.device)
                source_hash.update(chunk.tobytes())
            else:
                if arithmetic == "fp32":
                    source, work = encode_fp32(chunk, bits=bits)
                    for key, value in work.items():
                        if type(value) is int:
                            observer_work[key] = observer_work.get(key, 0) + value
                else:
                    source = (
                        encode9(chunk)
                        if bits == 9
                        else encode8(chunk, mode="zero-point8")
                    )
                for item in (source.codes, source.steps, source.centers):
                    source_hash.update(np.ascontiguousarray(item).tobytes())
                if mean == "valid":
                    prepared = valid_mean_source(
                        chunk, source, valid_k, device=values.device
                    )
                elif mean == "padded":
                    prepared = padded_mean_source(chunk, source, device=values.device)
                else:
                    prepared = prepare(source, device=values.device)
                if mean != "none":
                    offset_hash.update(np.ascontiguousarray(prepared.offset).tobytes())
            for panel, (bank, scales) in enumerate(banks):
                if bits is None:
                    columns = (
                        torch.from_numpy(np.ascontiguousarray(bank))
                        .to(values.device)
                        .float()
                    )
                    contribution = prepared @ columns
                    contribution.mul_(torch.from_numpy(scales).to(values.device)[None])
                elif receiver is not None:
                    contribution = receiver(
                        prepared, bank, scales, valid_k=valid_k, valid_rows=valid_m
                    )[1]
                else:
                    contribution = (affine_product if mean == "none" else mean_product)(
                        prepared, bank, scales
                    )[1]
                output[
                    first_m : first_m + valid_m, panel * 128 : (panel + 1) * 128
                ].add_(contribution[:valid_m])
                low_calls += 1
                high_calls += int(bits == 9)
                executed_rows += host_m
    output = output[:, : weights.columns]
    if weights.bias is not None:
        output.add_(torch.from_numpy(weights.bias).to(values.device)[None])
    record = dict(
        bits=bits,
        arithmetic=arithmetic,
        mean=mean,
        input_shape=list(values.shape),
        output_shape=list(output.shape),
        valid_k_per_group=[
            min(256, weights.reduction - group * 256)
            for group in range(len(weights.groups))
        ],
        zero_weight_k_padding=256 * len(weights.groups) - weights.reduction,
        zero_weight_n_padding=panels * 128 - weights.columns,
        source_grid_sha256=source_hash.hexdigest(),
        weight_grid_sha256=weights.grid_sha256,
        offset_metadata_sha256=offset_hash.hexdigest() if mean != "none" else None,
        logical_source_rows=rows * len(weights.groups),
        executed_prepared_source_rows=prepared_rows,
        logical_source_values=inputs.size,
        actual_normalization_values=prepared_rows * 256 if bits is not None else 0,
        host_low_dot_calls=low_calls,
        host_high_dot_calls=high_calls,
        host_low_dot_row_vectors=executed_rows,
        host_high_dot_row_vectors=executed_rows if bits == 9 else 0,
        logical_low_dot_row_vectors=rows * len(weights.groups) * panels,
        logical_high_dot_row_vectors=rows * len(weights.groups) * panels
        if bits == 9
        else 0,
        additional_matrix_products_for_mean_correction=0,
        observer_work=observer_work or None,
        native_output_store_performed=False,
    )
    if receiver is not None:
        work = receiver.report()
        record.update(
            receiver_work=work,
            host_low_dot_calls=work["products"]["host_low_dot_calls"],
            host_high_dot_calls=work["products"]["host_high_dot_calls"],
            host_low_dot_row_vectors=work["products"]["host_low_dot_rows"],
            host_high_dot_row_vectors=work["products"]["host_high_dot_rows"],
            logical_low_dot_row_vectors=work["products"]["logical_low_array_vectors"],
            logical_high_dot_row_vectors=work["products"]["logical_high_array_vectors"],
        )
    return output, record
