"""Ideal-reference posterior-gate regions and explicitly priced fallback bounds.

No candidate draws or device times are measured. Source-only radii do not
automatically enclose both finite kernels' arithmetic. Price multipliers are
comparison scenarios, not measurements of hardware energy or latency.
"""

import numpy as np


REGIONS = ("no_good_acceptance", "unresolved", "good_event_acceptance")
PAIR_PRICES = (1.0, 1.25, 1.5)


def admission_regions(radius_squared, reference_squared, budgets):
    """Classify the norm-only bracket without sampling or threshold slack."""
    if any(not np.isfinite(value).all() or np.any(value < 0)
           for value in (radius_squared, reference_squared)):
        raise ValueError("Finite nonnegative squared radii and reference norms required")
    if any(not np.isfinite(epsilon) or epsilon <= 0 for epsilon in budgets):
        raise ValueError("Positive finite relative budgets required")
    values = []
    for epsilon in budgets:
        possible = radius_squared <= epsilon**2 * reference_squared
        definite = radius_squared <= (epsilon / (1 + 2 * epsilon))**2 * reference_squared
        if np.any(definite & ~possible):
            raise ValueError("The numerical admission bracket is inconsistent")
        values.append(possible.astype(np.uint8) + definite.astype(np.uint8))
    return np.stack(values)


def acceptance_bounds(regions, alpha):
    if not 0 < alpha < 1:
        raise ValueError("Risk must be strictly between zero and one")
    if np.any((regions < 0) | (regions > 2)):
        raise ValueError("Unknown admission region")
    return np.where(regions == 2, 1 - alpha, 0), np.where(regions == 0, alpha, 1)


def normalized_cost_bounds(regions, alpha, cheap_ratio, pair_price):
    """Zero-observer-cost bounds; one minus these gives overhead headroom."""
    if not 0 <= cheap_ratio or not np.isfinite(cheap_ratio):
        raise ValueError("A finite nonnegative cheap-cost ratio is required")
    if not 0 <= pair_price or not np.isfinite(pair_price):
        raise ValueError("A finite nonnegative additional-reference price is required")
    low, high = acceptance_bounds(regions, alpha)
    return cheap_ratio + (1 - high) * pair_price, cheap_ratio + (1 - low) * pair_price


def service_demand(rows, reduction, columns):
    """A proposed INT8 K256 carrier versus BF16 K128, both N128.

    A4/A6 use that same carrier: no additional width speedup is assumed.
    Counts omit stalls, setup and memory costs, which are not zero by claim.
    """
    if rows < 1 or reduction < 1 or columns != 128:
        raise ValueError("Positive streamed rows/reduction and an N128 panel required")
    high_per_row = (reduction + 127) // 128
    cheap_per_row = (reduction + 255) // 256
    return {
        "high_issues_per_row": high_per_row,
        "cheap_issues_per_row": cheap_per_row,
        "high_issues": rows * high_per_row,
        "cheap_issues": rows * cheap_per_row,
        "original_bf16_source_bytes": rows * reduction * 2,
        "int8_carrier_source_bytes": rows * reduction,
        "w8_panel_payload_bytes": reduction * columns,
        "bf16_weight_reconstruction_bytes": reduction * columns * 2,
        "fp32_result_bytes": rows * columns * 4,
        "norm_squares": rows * columns,
        "cohort_norm_additions": rows * columns - 1,
        "separate_row_norm_additions": rows * (columns - 1),
    }
