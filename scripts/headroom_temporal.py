"""Reduce source precision only when it enables a cheaper legal integer path.

Keep INT8 source codes for direct fallback. Prefer the highest precision
whose exact temporal transform is representable and uses fewer nonzero
products than that INT8 direct comparator. No candidate product is computed
to make the choice. This rule does not guarantee unchanged network quality.
The precision decision uses all four supplied source frames. Exact lowering
does not imply per-output-frame causality of that decision; the caller must
provide a valid decision scope, such as an already available native chunk.
"""

import torch

from temporal_source_screen import inspect_source
from zero_aware_temporal import evaluate as evaluate_selected


def select(candidates, weights, *, policy="dynamic"):
    if not candidates or 8 not in candidates or not set(candidates) <= {6, 7, 8}:
        raise ValueError("INT8 baseline and optional INT6/7 candidates required")
    if policy not in ("dynamic", "weights-only"):
        raise ValueError("dynamic or prepared-weights-only precision policy required")
    original, exponents = candidates[8]
    _, baseline, _ = inspect_source(original, exponents, weights.block)
    chosen = torch.zeros_like(baseline, dtype=torch.int8)
    mixed = original.reshape(*original.shape[:2], -1, weights.block).clone()
    mixed_exponents = exponents.clone()
    if policy == "weights-only":
        bits = min(candidates)
        codes, exponent = candidates[bits]
        selected = weights.eligible[None].expand(chosen.shape)
        mixed = torch.where(selected[None, :, :, None], codes.reshape(mixed.shape), mixed)
        mixed_exponents = torch.where(selected[None], exponent, mixed_exponents)
        return mixed.reshape(original.shape), mixed_exponents, torch.where(selected, bits, chosen)
    for bits in sorted(candidates, reverse=True):
        codes, exponent = candidates[bits]
        if codes.shape != original.shape or exponent.shape != exponents.shape:
            raise ValueError("matching physical source grids required")
        eligible, direct, fast = inspect_source(codes, exponent, weights.block)
        if not torch.equal(direct, baseline):
            raise ValueError("candidate changed whole-group source-zero identity")
        selected = (chosen == 0) & eligible & weights.eligible[None] & (fast < baseline)
        chosen = torch.where(selected, bits, chosen)
        mask = selected[None, :, :, None]
        mixed = torch.where(mask, codes.reshape(mixed.shape), mixed)
        mixed_exponents = torch.where(selected[None], exponent, mixed_exponents)
    return mixed.reshape(original.shape), mixed_exponents, chosen


def evaluate(candidates, weights, *, force_direct=False, policy="dynamic"):
    codes, exponents, chosen = select(candidates, weights, policy=policy)
    output, stats = evaluate_selected(codes, exponents, weights, force_direct=force_direct)
    stats["selected_precision_row_k_groups"] = {
        "8-direct": int((chosen == 0).sum()),
        **{f"{bits}-{'fast' if policy == 'dynamic' else 'static'}": int((chosen == bits).sum())
           for bits in (8, 7, 6)},
    }
    return output, stats
