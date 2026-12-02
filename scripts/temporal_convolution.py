"""Bounded temporal-only INT convolution with exact guarded F(2,3) lowering.

Flatten spatial taps within each temporal frame; quantize each current
frame/row/K group once for a two-output tile. Odd native tails use direct
products only. No future native chunk is read or synthesized.
"""

from dataclasses import dataclass

import torch
from exact_temporal_winograd import TemporalWeights, evaluate, prepare as prepare_temporal
from probe_temporal_weight_guard import quantized_weights
from winograd_streaming import product
from zero_aware_temporal import direct_one, evaluate as evaluate_zero_aware
from headroom_temporal import evaluate as evaluate_headroom
from common_scale_source import prepare as prepare_common, evaluate as evaluate_common
from temporal_source_encoding import SourceReader
from continuation_grid import ProducerCells
from header_temporal_source import plan as plan_headers, evaluate as evaluate_headers
from two_tap_temporal import (Weights as TwoTapWeights, prepare as prepare_two_tap,
                              source_plan as plan_two_tap, evaluate as evaluate_two_tap)
from hybrid_temporal import Weights as HybridWeights, prepare as prepare_hybrid, evaluate as evaluate_hybrid
from affine_temporal_execution import (Weights as AffineProductWeights, prepare as prepare_affine,
                                       prepare_source as plan_affine, evaluate as evaluate_affine,
                                       validate_costs as validate_affine_costs)


@dataclass(frozen=True)
class Prepared:
    windows: tuple[TemporalWeights | TwoTapWeights | HybridWeights | AffineProductWeights, ...]
    channels: int
    outputs: int
    order: str = "channel-major"
    algorithm: str = "full-f2"
    post_scales: tuple[torch.Tensor, ...] | None = None


def prepare(weight: torch.Tensor, *, bits: int = 7, block: int = 256, order="channel-major", algorithm="full-f2"):
    if (weight.ndim != 5 or weight.shape[-3:] != (3, 3, 3)
            or order not in ("channel-major", "tap-major") or algorithm not in ("full-f2", "two-tap", "hybrid", "affine")):
        raise ValueError("dense temporal 3x3x3 weights required")
    axes = (2, 1, 3, 4, 0) if order == "channel-major" else (2, 3, 4, 1, 0)
    temporal = weight.float().permute(axes).reshape(3, -1, weight.shape[0])
    return prepare_planes(temporal, channels=weight.shape[1], bits=bits, block=block,
                          order=order, algorithm=algorithm)


def prepare_planes(temporal, *, channels, bits=7, block=256, order="tap-major", algorithm="full-f2"):
    """Prepare three tap planes independently of their spatial interpretation."""
    if (temporal.ndim != 3 or temporal.shape[0] != 3 or min(temporal.shape) < 1
            or channels < 1 or order not in ("channel-major", "tap-major")
            or algorithm not in ("full-f2", "two-tap", "hybrid", "affine")):
        raise ValueError("three nonempty tap/K/output planes with a supported layout required")
    codes, exponents = quantized_weights(temporal, bits, block)
    return prepare_encoded_planes(codes, exponents, channels=channels, block=block, order=order, algorithm=algorithm)


def prepare_encoded_planes(codes, exponents, *, channels, block=256, order="tap-major", algorithm="full-f2"):
    """Separate prepared code layout from the selected weight quantizer."""
    if channels < 1 or algorithm not in ("full-f2", "two-tap", "hybrid", "affine") or order not in ("channel-major", "tap-major"):
        raise ValueError("supported encoded three-tap layout required")
    windows = []
    for first in range(0, codes.shape[-1], 128):
        if algorithm == "affine":
            windows.append(prepare_affine(codes[:, :, first:first + 128],
                                          exponents[:, first:first + 128], block))
            continue
        if algorithm == "two-tap":
            windows.append(prepare_two_tap(codes[:, :, first:first + 128],
                                          exponents[:, first:first + 128], block))
            continue
        window = prepare_temporal(codes[:, :, first:first + 128],
                                  exponents[:, first:first + 128], block)
        # Eligibility was checked on wide integers. Ineligible K/N groups
        # never consume the transformed copy; keep only its byte container.
        window = TemporalWeights(window.codes, window.exponents,
                                 window.transformed.to(torch.int8), window.eligible, block)
        windows.append(prepare_hybrid(window) if algorithm == "hybrid" else window)
    return Prepared(tuple(windows), channels, codes.shape[-1], order, algorithm)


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
                source_header_format: str = "bf16", source_placement: str = "window",
                producer_pixel_batch: int = 4096, share_source_ranges: bool = False,
                producer_maximum_group: int = 32, header_source_spread: int | None = None,
                five_setup_budget_vectors: int = 0, affine_setup_budget_vectors: int = 0,
                affine_vector_update_cost: float = 0., affine_epilogue: str = "fp32"):
    supplied = isinstance(source, ProducerCells)
    if not supplied and not isinstance(source, torch.Tensor):
        raise ValueError('a raw tensor or explicit preencoded producer source is required')
    dimensions = len(source.shape)
    if (weights.post_scales is not None or dimensions != 5 or source.shape[1] != weights.channels or min(source.shape[2:]) < 3
            or bits not in (6, 7, 8) or tile_batch < 1 or (not supplied and not torch.isfinite(source).all())):
        raise ValueError("finite causally padded source and supported source format required")
    source_device = source.codes.device if supplied else source.device
    source_dtype = torch.bfloat16 if supplied else source.dtype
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
    if header_source_spread is not None and (header_source_spread not in (0, 1, 2)
            or bits != 8 or not zero_aware or source_placement != "producer"
            or adaptive_minimum_bits is not None or singleton_bits is not None
            or common_scale_spread is not None or headroom_policy != "dynamic"):
        raise ValueError("header-only selection requires an encoded producer, zero-aware A8 and spread0..2")
    if weights.algorithm == "two-tap" and (not zero_aware or adaptive_minimum_bits is not None
            or common_scale_spread is not None or header_source_spread is not None):
        raise ValueError("two-tap mode requires fixed source precision and zero-aware products")
    if weights.algorithm == "hybrid" and (not zero_aware or adaptive_minimum_bits is None
            or common_scale_spread is not None or header_source_spread is not None
            or headroom_policy != "dynamic"):
        raise ValueError("hybrid mode requires the existing dynamic headroom precision selector")
    if weights.algorithm == "affine" and (not zero_aware or adaptive_minimum_bits is not None
            or common_scale_spread is not None or header_source_spread is not None
            or headroom_policy != "dynamic"):
        raise ValueError("affine mode requires fixed precision and zero-aware products")
    validate_affine_costs(affine_setup_budget_vectors, affine_vector_update_cost)
    if affine_epilogue not in ("fp32", "int32") or (affine_epilogue != "fp32" and weights.algorithm != "affine"):
        raise ValueError("INT32 epilogue requires affine execution")
    if (affine_setup_budget_vectors < 0 or affine_vector_update_cost < 0
            or ((affine_setup_budget_vectors or affine_vector_update_cost) and weights.algorithm != "affine")):
        raise ValueError("affine cost hints require affine execution")
    if (five_setup_budget_vectors < 0 or (five_setup_budget_vectors and weights.algorithm != "two-tap")):
        raise ValueError("setup budget is supported only for fixed-precision two-tap execution")
    reader = SourceReader(source, block=weights.windows[0].block, order=weights.order,
                          codec=source_codec, header_format=source_header_format,
                          placement=source_placement, pixel_batch=producer_pixel_batch,
                          share_ranges=share_source_ranges, producer_maximum_group=producer_maximum_group)
    batch = source.shape[0]
    time, height, width = (size - 2 for size in source.shape[2:])
    output = torch.empty(time, batch * height * width, weights.outputs,
                         dtype=torch.float32, device=source_device)
    stats = {"K": weights.windows[0].block, "N": 128, "activation_bits": bits,
             "k_order": weights.order,
             "temporal_algorithm": weights.algorithm,
             "force_direct": force_direct, "native_output_frames": time,
             "paired_output_frames": time - time % 2, "unpaired_output_frames": time % 2,
             "integer_partial_vectors": 0, "fast_rows_k_n_groups": 0,
             "direct_rows_k_n_groups": 0, "activation_groups_observed": 0,
             "reference_zero_products_not_elided": not zero_aware}
    if weights.algorithm == "two-tap":
        stats.update(direct_equal_code_reuse=True, source_plan_row_k_groups=0,
                     direct_reuse_partial_vectors=0, five_setup_budget_vectors=five_setup_budget_vectors,
                     setup_rejected_k_n_groups=0, selected_shared_weight_planes=0,
                     candidate_saved_vectors_before_setup=0)
    if weights.algorithm == "hybrid":
        stats.update(direct_equal_code_reuse=True, source_plan_row_k_groups=0,
                     direct_reuse_partial_vectors=0,
                     algorithm_row_k_n_groups={"four": 0, "five": 0, "direct": 0})
    if weights.algorithm == "affine":
        stats.update(direct_equal_code_reuse=True, source_plan_row_k_groups=0,
                     direct_reuse_partial_vectors=0, strong_union_partial_vectors=0,
                     affine_correction_vector_updates=0, affine_weight_correction_vector_updates=0,
                     affine_saved_vectors_before_cost=0, affine_setup_rejected_k_groups=0,
                     affine_selected_rows=0, ordinary_four_selected_rows=0,
                     affine_net_saved_vector_equivalents=0.,
                     affine_setup_budget_vectors=affine_setup_budget_vectors,
                     affine_vector_update_cost=affine_vector_update_cost,
                     affine_epilogue=affine_epilogue, integer_epilogue_rows=0,
                     integer_core_conversion_values=0, integer_output_conversion_values=0)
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
    if header_source_spread is not None:
        stats.update(header_source_spread=header_source_spread,
                     source_header_plan_groups=0,
                     selected_precision_row_k_n_groups={"8-direct": 0, "header7-fast": 0})
    for first in range(0, time, 2):
        paired = first + 1 < time
        frames = 4 if paired else 3
        for start in range(0, batch * height * width, tile_batch):
            end = min(start + tile_batch, batch * height * width)
            positions = torch.arange(start, end, device=source_device)
            current_bits = singleton_bits if not paired and singleton_bits is not None else bits
            widths = [current_bits]
            if paired and adaptive_minimum_bits is not None:
                widths.extend(range(7, adaptive_minimum_bits - 1, -1))
            header_plan = None
            if paired and header_source_spread is not None:
                cells = reader.encoded_window(positions, first_frame=first, frames=frames)
                header_plan = plan_headers(cells.headers, group=cells.group,
                                           block=weights.windows[0].block,
                                           maximum_spread=header_source_spread)
                stats["source_header_plan_groups"] += header_plan.eligible.numel()
            else:
                candidates = reader.read(positions, height=height, width=width, first_frame=first,
                                         frames=frames, widths=widths)
                codes, exponents = candidates[current_bits]
            common = None
            two_tap = None
            if paired and weights.algorithm in ("two-tap", "hybrid"):
                two_tap = plan_two_tap(codes, exponents, weights.windows[0].block)
                stats["source_plan_row_k_groups"] += two_tap[4].numel()
            affine_source = None
            if paired and weights.algorithm == "affine":
                affine_source = plan_affine(codes, exponents, weights.windows[0].block)
                stats["source_plan_row_k_groups"] += affine_source.affine.eligible.numel()
            if paired and common_scale_spread is not None:
                common = prepare_common(codes, exponents, block=weights.windows[0].block,
                                        maximum_spread=common_scale_spread,
                                        boundary_policy=common_scale_boundary)
                stats["source_header_groups_reduced"] += exponents.numel()
                stats["source_values_recoded"] += codes.numel()
            for index, window in enumerate(weights.windows):
                column = index * 128
                if paired:
                    if affine_source is not None:
                        result, current = evaluate_affine(codes, exponents, window, force_direct=force_direct,
                                                          prepared_source=affine_source,
                                                          setup_budget_vectors=affine_setup_budget_vectors,
                                                          vector_update_cost=affine_vector_update_cost,
                                                          epilogue=affine_epilogue)
                        for label in ("direct_reuse_partial_vectors", "strong_union_partial_vectors",
                                      "affine_correction_vector_updates", "affine_weight_correction_vector_updates",
                                      "affine_saved_vectors_before_cost", "affine_setup_rejected_k_groups",
                                      "affine_selected_rows", "ordinary_four_selected_rows",
                                      "affine_net_saved_vector_equivalents", "integer_epilogue_rows",
                                      "integer_core_conversion_values", "integer_output_conversion_values"):
                            stats[label] += current[label]
                    elif weights.algorithm == "hybrid":
                        result, current = evaluate_hybrid(candidates, window, force_direct=force_direct,
                                                          prepared_source=two_tap)
                        stats["direct_reuse_partial_vectors"] += current["direct_reuse_partial_vectors"]
                        for label, count in current["selected_precision_row_k_groups"].items():
                            stats["selected_precision_row_k_n_groups"][label] += count
                        for label, count in current["algorithm_row_k_groups"].items():
                            stats["algorithm_row_k_n_groups"][label] += count
                    elif two_tap is not None:
                        result, current = evaluate_two_tap(codes, exponents, window, force_direct=force_direct,
                                                           prepared_source=two_tap,
                                                           setup_budget_vectors=five_setup_budget_vectors)
                        stats["direct_reuse_partial_vectors"] += current["direct_reuse_partial_vectors"]
                        stats["setup_rejected_k_n_groups"] += current["setup_rejected_k_groups"]
                        for label in ("selected_shared_weight_planes", "candidate_saved_vectors_before_setup"):
                            stats[label] += current[label]
                    elif header_plan is not None:
                        result, current = evaluate_headers(cells, header_plan, window, force_direct=force_direct)
                        reader.record_recoding(header_plan.original_exponents.numel())
                        for label, count in current["selected_precision_row_k_groups"].items():
                            stats["selected_precision_row_k_n_groups"][label] += count
                    elif common is not None:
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
                    if weights.algorithm in ("two-tap", "hybrid", "affine"):
                        stats["direct_reuse_partial_vectors"] += issued
                    if weights.algorithm == "affine":
                        stats["strong_union_partial_vectors"] += issued
                    if weights.algorithm == "hybrid":
                        stats["algorithm_row_k_n_groups"]["direct"] += groups
                    stats["direct_rows_k_n_groups"] += groups
                    if (adaptive_minimum_bits is not None or common_scale_spread is not None
                            or header_source_spread is not None):
                        stats["selected_precision_row_k_n_groups"]["8-direct"] += groups
    if bias is not None:
        output += bias.float()
    stats.update(reader.statistics)
    if not torch.isfinite(output).all():
        raise ValueError("nonfinite temporal convolution output")
    result = output.reshape(time, batch, height, width, weights.outputs).permute(1, 4, 0, 2, 3)
    return result.to(source_dtype).contiguous(), stats
