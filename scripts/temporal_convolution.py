"""Bounded temporal-only INT convolution with exact guarded F(2,3) lowering.

Flatten spatial taps within each temporal frame; quantize each current
frame/row/K group once for a two-output tile. Odd native tails use direct
products only. No future native chunk is read or synthesized.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from causal_video_samples import spatial_rows
from exact_temporal_winograd import TemporalWeights, evaluate, prepare as prepare_temporal
from probe_temporal_weight_guard import quantized_weights
from temporal_source_screen import encode_source
from winograd_streaming import product
from zero_aware_temporal import direct_one, evaluate as evaluate_zero_aware
from headroom_temporal import evaluate as evaluate_headroom
from common_scale_source import prepare as prepare_common, evaluate as evaluate_common
from continuation_codec import encode as encode_cells, quantize as quantize_cells


@dataclass(frozen=True)
class Prepared:
    windows: tuple[TemporalWeights, ...]
    channels: int
    outputs: int
    order: str = "channel-major"


def prepare(weight: torch.Tensor, *, bits: int = 7, block: int = 256, order="channel-major"):
    if (weight.ndim != 5 or weight.shape[-3:] != (3, 3, 3)
            or order not in ("channel-major", "tap-major")):
        raise ValueError("dense temporal 3x3x3 weights required")
    axes = (2, 1, 3, 4, 0) if order == "channel-major" else (2, 3, 4, 1, 0)
    temporal = weight.float().permute(axes).reshape(3, -1, weight.shape[0])
    codes, exponents = quantized_weights(temporal, bits, block)
    windows = []
    for first in range(0, weight.shape[0], 128):
        window = prepare_temporal(codes[:, :, first:first + 128],
                                  exponents[:, first:first + 128], block)
        # Eligibility was checked on wide integers. Ineligible K/N groups
        # never consume the transformed copy; keep only its byte container.
        windows.append(TemporalWeights(window.codes, window.exponents,
                                       window.transformed.to(torch.int8), window.eligible, block))
    return Prepared(tuple(windows), weight.shape[1], weight.shape[0], order)


def single(codes, exponents, weights):
    result = None
    for group in range(codes.shape[-1] // weights.block):
        start, end = group * weights.block, (group + 1) * weights.block
        partial = None
        for tap in range(3):
            value = product(codes[tap, :, start:end][None].to(torch.bfloat16),
                            weights.codes[tap, start:end][None].to(torch.bfloat16))[0]
            value = torch.ldexp(value, exponents[tap, :, group, None]
                                + weights.exponents[group, None])
            partial = value if partial is None else partial + value
        result = partial if result is None else result + partial
    return result


def convolution(source: torch.Tensor, weights: Prepared, bias=None, *, bits: int = 7,
                tile_batch: int = 256, force_direct: bool = False, zero_aware: bool = False,
                adaptive_minimum_bits: int | None = None, singleton_bits: int | None = None,
                headroom_policy: str = "dynamic", common_scale_spread: int | None = None,
                common_scale_boundary: str = "containing", source_codec: str = "bf16",
                source_header_format: str = "bf16"):
    if (source.ndim != 5 or source.shape[1] != weights.channels or min(source.shape[2:]) < 3
            or bits not in (6, 7, 8) or tile_batch < 1 or not torch.isfinite(source).all()):
        raise ValueError("finite causally padded source and supported source format required")
    if adaptive_minimum_bits is not None and (adaptive_minimum_bits not in (6, 7, 8)
                                               or not zero_aware or bits != 8):
        raise ValueError("adaptive selection requires zero-aware INT8 baseline and minimum width6..8")
    if singleton_bits is not None and (singleton_bits not in (6, 7, 8) or adaptive_minimum_bits is not None):
        raise ValueError("singleton override requires fixed paired precision and width6..8")
    if common_scale_spread is not None and (common_scale_spread not in (0, 1, 2)
            or bits != 8 or not zero_aware or adaptive_minimum_bits is not None
            or singleton_bits is not None or headroom_policy != "dynamic"):
        raise ValueError("common-scale control requires a zero-aware INT8 baseline and spread0..2")
    if common_scale_boundary not in ("containing", "nearest") or (common_scale_spread is None
                                                                 and common_scale_boundary != "containing"):
        raise ValueError("boundary policy requires common-scale source control")
    if source_codec not in ("bf16", "cells8", "continuation9") or (source_codec != "bf16"
                                                                 and source.dtype != torch.bfloat16):
        raise ValueError("encoded source cells require original BF16 operands")
    if source_header_format not in ("bf16", "class12") or (source_codec == "bf16"
                                                           and source_header_format != "bf16"):
        raise ValueError("packed range headers require an encoded source representation")
    batch = source.shape[0]
    time, height, width = (size - 2 for size in source.shape[2:])
    output = torch.empty(time, batch * height * width, weights.outputs,
                         dtype=torch.float32, device=source.device)
    stats = {"K": weights.windows[0].block, "N": 128, "activation_bits": bits,
             "k_order": weights.order,
             "force_direct": force_direct, "native_output_frames": time,
             "paired_output_frames": time - time % 2, "unpaired_output_frames": time % 2,
             "integer_partial_vectors": 0, "fast_rows_k_n_groups": 0,
             "direct_rows_k_n_groups": 0, "activation_groups_observed": 0,
             "reference_zero_products_not_elided": not zero_aware}
    if source_codec != "bf16":
        stats.update(source_codec=source_codec, source_cell_groups_observed=0,
                     source_header_format=source_header_format,
                     receiver_groups_from_headers=0, receiver_values_recoded=0,
                     source_payload_bytes=0, source_bf16_bytes_equivalent=0)
    if singleton_bits is not None:
        stats["singleton_bits"] = singleton_bits
    if adaptive_minimum_bits is not None:
        stats.update(adaptive_minimum_bits=adaptive_minimum_bits,
                     selected_precision_row_k_n_groups={key: 0 for key in (
                         "8-direct", "8-fast", "7-fast", "6-fast")})
    if common_scale_spread is not None:
        stats.update(common_scale_spread=common_scale_spread,
                     common_scale_boundary=common_scale_boundary,
                     source_header_groups_reduced=0, source_values_recoded=0,
                     selected_precision_row_k_n_groups={"8-direct": 0, "common7-fast": 0})
    for first in range(0, time, 2):
        paired = first + 1 < time
        frames = 4 if paired else 3
        for start in range(0, batch * height * width, tile_batch):
            end = min(start + tile_batch, batch * height * width)
            positions = torch.arange(start, end, device=source.device)
            values = spatial_rows(source, positions, height, width, first, frames, order=weights.order)
            # The encoder's fourth frame is all zero only for an unpaired
            # direct tail; it is not consumed by a product or treated as data.
            encoded_values = values if paired else torch.cat((values, torch.zeros_like(values[:1])))
            current_bits = singleton_bits if not paired and singleton_bits is not None else bits
            block = weights.windows[0].block
            cells = None
            if source_codec != "bf16":
                padded = functional.pad(encoded_values, (0, (-encoded_values.shape[-1]) % block))
                cells = encode_cells(padded, with_continuation=source_codec == "continuation9",
                                     header_format=source_header_format)
                codes, exponents = quantize_cells(cells, current_bits, block=block)
                groups = frames * codes.shape[1] * exponents.shape[-1]
                stats["source_cell_groups_observed"] += groups * (block // cells.group)
                stats["activation_groups_observed"] += groups * (block // cells.group)
                stats["receiver_groups_from_headers"] += groups
                stats["receiver_values_recoded"] += groups * block
                side_bytes = block // 8 if source_codec == "continuation9" else 0
                header_bytes = (3 * ((block // cells.group + 1) // 2) if source_header_format == "class12"
                                else 2 * block // cells.group)
                stats["source_payload_bytes"] += groups * (block + side_bytes + header_bytes)
                stats["source_bf16_bytes_equivalent"] += groups * block * 2
            else:
                codes, exponents = encode_source(encoded_values, current_bits, block)
                stats["activation_groups_observed"] += frames * codes.shape[1] * exponents.shape[-1]
            candidates = {8: (codes, exponents)}
            if paired and adaptive_minimum_bits is not None:
                for width_bits in range(7, adaptive_minimum_bits - 1, -1):
                    if cells is not None:
                        candidates[width_bits] = quantize_cells(cells, width_bits, block=block)
                        groups = frames * codes.shape[1] * exponents.shape[-1]
                        stats["receiver_groups_from_headers"] += groups
                        stats["receiver_values_recoded"] += groups * block
                    else:
                        candidates[width_bits] = encode_source(encoded_values, width_bits, block)
                        stats["activation_groups_observed"] += frames * codes.shape[1] * exponents.shape[-1]
            common = None
            if paired and common_scale_spread is not None:
                common = prepare_common(codes, exponents, block=weights.windows[0].block,
                                        maximum_spread=common_scale_spread,
                                        boundary_policy=common_scale_boundary)
                stats["source_header_groups_reduced"] += exponents.numel()
                stats["source_values_recoded"] += codes.numel()
            for index, window in enumerate(weights.windows):
                column = index * 128
                if paired:
                    if common is not None:
                        result, current = evaluate_common(common, window, force_direct=force_direct)
                        for label, count in current["selected_precision_row_k_groups"].items():
                            stats["selected_precision_row_k_n_groups"][label] += count
                    elif adaptive_minimum_bits is not None:
                        result, current = evaluate_headroom(candidates, window, force_direct=force_direct,
                                                            policy=headroom_policy)
                        for label, count in current["selected_precision_row_k_groups"].items():
                            counts = stats["selected_precision_row_k_n_groups"]
                            counts[label] = counts.get(label, 0) + count
                    else:
                        evaluator = evaluate_zero_aware if zero_aware else evaluate
                        result, current = evaluator(codes, exponents, window, force_direct=force_direct)
                    output[first:first + 2, start:end, column:column + result.shape[-1]] = result.transpose(0, 1)
                    stats["integer_partial_vectors"] += current["issued_partial_vectors"]
                    stats["fast_rows_k_n_groups"] += sum(current["fast_rows_per_group"])
                    stats["direct_rows_k_n_groups"] += sum(current["direct_rows_per_group"])
                else:
                    if zero_aware:
                        result, issued = direct_one(codes[:3], exponents[:3], window)
                    else:
                        result = single(codes[:3], exponents[:3], window)
                        issued = 3 * codes.shape[1] * exponents.shape[-1]
                    output[first, start:end, column:column + result.shape[-1]] = result
                    groups = codes.shape[1] * exponents.shape[-1]
                    stats["integer_partial_vectors"] += issued
                    stats["direct_rows_k_n_groups"] += groups
                    if adaptive_minimum_bits is not None or common_scale_spread is not None:
                        stats["selected_precision_row_k_n_groups"]["8-direct"] += groups
    if bias is not None:
        output += bias.float()
    if not torch.isfinite(output).all():
        raise ValueError("nonfinite temporal convolution output")
    result = output.reshape(time, batch, height, width, weights.outputs).permute(1, 4, 0, 2, 3)
    return result.to(source.dtype).contiguous(), stats
