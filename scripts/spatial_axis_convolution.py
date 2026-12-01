"""Apply guarded three-tap paths along the vertical axis of a 2D convolution.

Existing one-axis Winograd is the algorithmic baseline. Horizontal taps and
channels form K=3C; vertical output pairs supply the same four source planes
as the temporal reference. No extra output is computed for an odd-height
tail. This oracle independently quantizes overlapping windows, not a
persistent encoded line buffer. Layout conversion and row compaction cost
must be included in any later hardware model.
"""

from dataclasses import replace
from math import ceil

import torch
import torch.nn.functional as functional

from common_weight_scale import encode as encode_weights, evaluate as evaluate_scaled, single as single_scaled
from factored_temporal import evaluate as evaluate_factored, plan as factored_plan, prepare as prepare_factored
from headroom_temporal import evaluate as evaluate_headroom
from hybrid_temporal import evaluate as evaluate_hybrid
from temporal_convolution import prepare_encoded_planes, prepare_planes
from temporal_source_screen import encode_source_candidates
from two_tap_temporal import evaluate as evaluate_five, source_plan
from zero_aware_temporal import direct_one, evaluate as evaluate_four


def prepare(weight, *, bits=7, block=256, algorithm="two-tap", weight_format="pot", weight_limit=None):
    if weight.ndim != 4 or weight.shape[-2:] != (3, 3):
        raise ValueError("dense [output,channel,3,3] weights required")
    planes = weight.float().permute(2, 3, 1, 0).reshape(3, -1, weight.shape[0])
    base_algorithm = "hybrid" if algorithm == "factored" else algorithm
    if weight_format == "pot" and weight_limit is None:
        prepared = prepare_planes(planes, channels=weight.shape[1], bits=bits, block=block,
                                  order="tap-major", algorithm=base_algorithm)
    else:
        if algorithm not in ("two-tap", "factored") or bits not in (6, 7, 8):
            raise ValueError("common post-block scales require fixed-precision five/factored paths")
        limit = (1 << (bits - 1)) - 1 if weight_limit is None else weight_limit
        codes, exponents, scale = encode_weights(planes, limit=limit, format=weight_format, block=block)
        prepared = prepare_encoded_planes(codes, exponents, channels=weight.shape[1], block=block,
                                          order="tap-major", algorithm=base_algorithm)
        prepared = replace(prepared, post_scales=tuple(scale[:, first:first + 128]
                                                      for first in range(0, weight.shape[0], 128)))
    if algorithm == "factored":
        windows = tuple(prepare_factored(window.full, window.five) for window in prepared.windows)
        prepared = replace(prepared, windows=windows, algorithm=algorithm)
    return prepared


def gather(padded, positions, *, height_pairs, width, planes, singleton=False):
    batch = positions // (height_pairs * width)
    row = ((positions // width) % height_pairs) * 2
    column = positions % width
    if singleton:
        row = torch.full_like(row, padded.shape[1] - 3)
    return torch.stack([
        torch.stack([padded[batch, row + vertical, column + horizontal]
                     for horizontal in range(3)], dim=1).flatten(1)
        for vertical in range(planes)])


def convolution(values, weights, bias=None, *, padding=1, tile_batch=1024,
                minimum_bits=8, force_direct=False, five_setup_budget_vectors=0):
    if (values.ndim != 4 or values.shape[1] != weights.channels or padding not in (0, 1)
            or min(values.shape) < 1 or minimum_bits not in (6, 7, 8) or tile_batch < 1
            or not torch.isfinite(values).all() or weights.order != "tap-major"
            or (weights.algorithm in ("two-tap", "factored") and minimum_bits != 8)
            or five_setup_budget_vectors < 0 or (five_setup_budget_vectors and weights.algorithm != "two-tap")):
        raise ValueError("finite NCHW input, tap-major weights and supported precision policy required")
    batch, _, input_height, input_width = values.shape
    height, width = input_height + 2 * padding - 2, input_width + 2 * padding - 2
    if min(height, width) < 1:
        raise ValueError("empty convolution output")
    padded = functional.pad(values, (padding,) * 4).permute(0, 2, 3, 1).contiguous()
    result = torch.empty(batch, height, width, weights.outputs, device=values.device, dtype=torch.float32)
    block = weights.windows[0].block
    groups, windows = weights.windows[0].codes.shape[1] // block, len(weights.windows)
    stats = {"K": block, "N": 128, "axis": "vertical", "k_order": "horizontal-tap-channel",
             "algorithm": weights.algorithm, "minimum_bits": minimum_bits, "force_direct": force_direct,
             "five_setup_budget_vectors": five_setup_budget_vectors,
             "setup_rejected_k_n_groups": 0, "selected_shared_weight_planes": 0,
             "candidate_saved_vectors_before_setup": 0,
             "integer_partial_vectors": 0, "direct_reuse_partial_vectors": 0,
             "fast_rows_k_n_groups": 0, "direct_rows_k_n_groups": 0,
             "source_plan_row_k_groups": 0, "source_values_max_observed": 0,
             "selected_precision_row_k_n_groups": {label: 0 for label in ("8-direct", "8-fast", "7-fast", "6-fast")},
             "algorithm_row_k_n_groups": {"four": 0, "five": 0, "direct": 0},
             "unsplit_im2col_geometric_partial_vectors": batch * height * width * ceil(9 * weights.channels / block) * windows,
             "axis_direct_geometric_partial_vectors": batch * width * (height // 2 * 6 + height % 2 * 3) * groups * windows,
             "source_nhwc_copy_bytes": padded.numel() * padded.element_size()}
    if weights.algorithm == "factored":
        stats["factored_four_rows_k_n_groups"] = 0
    if weights.post_scales is not None:
        stats["post_scale_scalar_multiplications"] = 0
    for paired, rows in ((True, batch * (height // 2) * width), (False, batch * (height % 2) * width)):
        for first in range(0, rows, tile_batch):
            positions = torch.arange(first, min(first + tile_batch, rows), device=values.device)
            raw = gather(padded, positions, height_pairs=height // 2 if paired else 1,
                         width=width, planes=4 if paired else 3, singleton=not paired)
            widths = range(8, minimum_bits - 1, -1) if paired else (8,)
            candidates = encode_source_candidates(raw, widths, block)
            codes, exponents = candidates[8]
            stats["source_values_max_observed"] += raw.numel()
            plan = source_plan(codes, exponents, block) if paired and weights.algorithm in ("two-tap", "hybrid") else None
            if paired and weights.algorithm == "factored":
                plan = factored_plan(codes, exponents, block)
            if plan is not None:
                stats["source_plan_row_k_groups"] += plan[3 if weights.algorithm == "factored" else 4].numel()
            if paired:
                batch_index = positions // ((height // 2) * width)
                row = ((positions // width) % (height // 2)) * 2
            else:
                batch_index = positions // width
                row = torch.full_like(positions, height - 1)
            column = positions % width
            for index, window in enumerate(weights.windows):
                scale = weights.post_scales[index] if weights.post_scales is not None else None
                if not paired:
                    if scale is None:
                        partial, issued = direct_one(codes, exponents, window)
                    else:
                        partial, issued, multiplications = single_scaled(codes, exponents, window, scale)
                        stats["post_scale_scalar_multiplications"] += multiplications
                    count = positions.numel() * groups
                    stats["direct_rows_k_n_groups"] += count
                    stats["algorithm_row_k_n_groups"]["direct"] += count
                    stats["selected_precision_row_k_n_groups"]["8-direct"] += count
                    stats["direct_reuse_partial_vectors"] += issued
                    result[batch_index, row, column, index * 128:index * 128 + partial.shape[-1]] = partial
                else:
                    if weights.algorithm == "factored":
                        partial, current = evaluate_scaled(codes, exponents, window, scale, evaluate_factored, force_direct=force_direct,
                                                             prepared_source=plan)
                        stats["factored_four_rows_k_n_groups"] += current["factored_four_rows"]
                    elif weights.algorithm == "hybrid":
                        partial, current = evaluate_hybrid(candidates, window, force_direct=force_direct, prepared_source=plan)
                    elif weights.algorithm == "two-tap":
                        partial, current = evaluate_scaled(codes, exponents, window, scale, evaluate_five, force_direct=force_direct,
                                                         prepared_source=plan, setup_budget_vectors=five_setup_budget_vectors)
                        stats["setup_rejected_k_n_groups"] += current["setup_rejected_k_groups"]
                        for label in ("selected_shared_weight_planes", "candidate_saved_vectors_before_setup"):
                            stats[label] += current[label]
                    else:
                        partial, current = evaluate_headroom(candidates, window, force_direct=force_direct)
                    if scale is not None:
                        stats["post_scale_scalar_multiplications"] += current["post_scale_scalar_multiplications"]
                    issued = current["issued_partial_vectors"]
                    fast, direct = sum(current["fast_rows_per_group"]), sum(current["direct_rows_per_group"])
                    stats["fast_rows_k_n_groups"] += fast
                    stats["direct_rows_k_n_groups"] += direct
                    if "selected_precision_row_k_groups" in current:
                        for label, count in current["selected_precision_row_k_groups"].items():
                            stats["selected_precision_row_k_n_groups"][label] += count
                    if "algorithm_row_k_groups" in current:
                        for label, count in current["algorithm_row_k_groups"].items():
                            stats["algorithm_row_k_n_groups"][label] += count
                    else:
                        label = "five" if weights.algorithm == "two-tap" else "four"
                        stats["algorithm_row_k_n_groups"][label] += fast
                        stats["algorithm_row_k_n_groups"]["direct"] += direct
                    stats["direct_reuse_partial_vectors"] += current.get("direct_reuse_partial_vectors", 0)
                    for offset in range(2):
                        result[batch_index, row + offset, column, index * 128:index * 128 + partial.shape[-1]] = partial[:, offset]
                stats["integer_partial_vectors"] += issued
    if weights.algorithm == "full-f2":
        # This comparator does not count pairwise-code reuse for paired rows.
        stats.pop("direct_reuse_partial_vectors")
    if bias is not None:
        result += bias.float()
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite guarded spatial convolution")
    return result.permute(0, 3, 1, 2).to(values.dtype).contiguous(), stats
