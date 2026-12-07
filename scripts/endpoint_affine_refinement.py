"""Current-row endpoint recoding of the existing shared half-step query.

Generic shifted bit slicing is established prior work (including Panacea).
This experiment tests a fixed degree4 admission rule with existing current
queries, not a new integer identity. Endpoint queries and retained-carrier
reads are additional proposed work, not a fused or free hardware operation.
"""

from dataclasses import dataclass

import numpy as np

from affine_shared_refinement import prepare as shared_prepare


@dataclass(frozen=True)
class Selected:
    low: np.ndarray
    high: np.ndarray
    centers: np.ndarray
    steps: np.ndarray
    formats: np.ndarray
    refined: np.ndarray
    statistics: dict

    def full_codes(self):
        return (
            self.low.astype(np.int32)
            + 256 * self.high.astype(np.int32)
            + self.centers[..., None].astype(np.int32)
        )


def header_endpoints(prepared):
    """Monotone FP32 queries from the existing current-range header.

    The lower division already produced the coarse zero point. Reuse its
    quotient; compute only the additional upper/step division. These scalar
    headers precede the value-query stream. No integer-source reduction is
    required to determine the endpoints.
    """
    lower = np.rint(np.float32(-2) * prepared.header.negative_lower_normalized)
    upper = np.rint(np.float32(2) * (prepared.header.upper / prepared.coarse.steps))
    return lower.astype(np.int32), upper.astype(np.int32)


def prepare(values, *, endpoint_provider="reduced", extra_coarse_center=False):
    """Keep old admitted rows; try two anchored formats only on rejected rows.

    Formats: 0=coarse affine8, 1=old balanced fine, 2=lower endpoint,
    3=upper endpoint, 4=optional twice-coarse center on remaining rejects.
    Among newly admitted endpoint formats, smaller HIGH
    degree wins, with lower endpoint winning ties. This is a fixed rule,
    not a calibrated cost optimum. Selected fine values remain unchanged.
    """
    if endpoint_provider not in ("reduced", "header"):
        raise ValueError("a reduced or current-header endpoint provider is required")
    if type(extra_coarse_center) is not bool:
        raise ValueError("extra_coarse_center must be a boolean")
    old = shared_prepare(values)
    fine = old.fine.codes
    # Shared preparation sets gain_eligible to the current nonzero-range mask.
    # Reuse it rather than reducing source values again to detect zero rows.
    active = old.selection.gain_eligible
    deferred = active & ~old.selection.refined
    if endpoint_provider == "header":
        lower, upper = header_endpoints(old)
    else:
        lower = np.minimum(fine.min(axis=-1), 0)
        upper = np.maximum(fine.max(axis=-1), 0)
    legal = upper - lower <= 511
    lower_center = lower + 128
    upper_center = upper - 127
    lower_high = ((fine - lower_center[..., None] + 128) // 256).astype(np.int32)
    upper_high = ((fine - upper_center[..., None] + 128) // 256).astype(np.int32)
    lower_degree = np.count_nonzero(lower_high, axis=-1)
    upper_degree = np.count_nonzero(upper_high, axis=-1)
    if endpoint_provider == "header":
        # Values above four cannot be admitted; capping both counts at five
        # preserves every qualifying minimum/tie without a full-width counter.
        lower_degree = np.minimum(lower_degree, 5).astype(np.uint8)
        upper_degree = np.minimum(upper_degree, 5).astype(np.uint8)
    use_lower = deferred & legal & (lower_degree <= 4) & (lower_degree <= upper_degree)
    use_upper = deferred & legal & (upper_degree <= 4) & ~use_lower
    anchor = use_lower | use_upper
    refined = old.selection.refined | anchor
    formats = np.where(old.selection.refined, 1, 0).astype(np.uint8)
    formats[use_lower] = 2
    formats[use_upper] = 3
    high = np.where(old.selection.refined[..., None], (fine + 128) // 256, 0)
    high = np.where(use_lower[..., None], lower_high, high)
    high = np.where(use_upper[..., None], upper_high, high)
    centers = np.where(old.selection.refined, 0, old.coarse.centers)
    centers = np.where(use_lower, lower_center, centers)
    centers = np.where(use_upper, upper_center, centers).astype(np.int16)
    if extra_coarse_center:
        coarse = old.coarse.codes.astype(np.int16)
        residual = fine - 2 * (coarse + old.coarse.centers[..., None])
        if np.any(np.abs(residual) > 1):
            raise ValueError("coarse-center rule requires the divided-source invariant")
        # qf - 2*C = 2*b + r. These byte-boundary tests avoid a new
        # center division, extrema reduction, or general integer division.
        extra_high = np.where(
            (coarse < -64) | ((coarse == -64) & (residual == -1)),
            -1,
            np.where(
                (coarse > 64) | ((coarse == 64) & (residual >= 0)), 1, 0
            ),
        ).astype(np.int8)
        extra_degree = np.minimum(np.count_nonzero(extra_high, axis=-1), 5)
        use_extra = active & ~refined & (extra_degree <= 4)
        refined = refined | use_extra
        formats[use_extra] = 4
        high = np.where(use_extra[..., None], extra_high, high)
        centers = np.where(use_extra, 2 * old.coarse.centers, centers).astype(np.int16)
    full = np.where(
        refined[..., None],
        fine,
        old.coarse.codes.astype(np.int32) + old.coarse.centers[..., None],
    )
    low = full - centers[..., None].astype(np.int32) - 256 * high
    assert np.abs(high[anchor]).max(initial=0) <= 1
    assert low.min(initial=0) >= -128 and low.max(initial=0) <= 127
    assert np.count_nonzero(high, axis=-1).max(initial=0) <= 4
    header = endpoint_provider == "header"
    stats = dict(
        shared_preparation=old.statistics,
        additional_endpoint_refined_rows=int(anchor.sum()),
        endpoint_format_histogram=np.bincount(
            formats.ravel(), minlength=5 if extra_coarse_center else 4
        ).tolist(),
        unrepresentable_anchor_rows=int((deferred & ~legal).sum()),
        deferred_rows=int(deferred.sum()),
        # Endpoints must be available before a deferred tail-count pass. Pay
        # their reductions on ALL rows during original carrier production;
        # whether a row is deferred is only known at the end of that pass.
        endpoint_reduction_integer_comparisons=int(
            0 if header else 2 * (values.shape[-1] - 1) * deferred.size
        ),
        endpoint_tail_comparisons=int(
            2 * values.size if header else 2 * values.shape[-1] * deferred.sum()
        ),
        proposed_additional_carrier_read_bytes=int(
            0 if header else ((12 * values.shape[-1] + 7) // 8) * deferred.sum()
        ),
        actual_dense_reference_code_bytes=int(fine.nbytes + low.nbytes + high.nbytes),
        source_offset_rows=int(np.count_nonzero(centers)),
        source_sparse_entries=int(np.count_nonzero(high)),
        source_low_live_rows=int(np.any(low != 0, axis=-1).sum()),
        coexisting_offset_high_rows=int(
            np.count_nonzero((centers != 0) & np.any(high != 0, axis=-1))
        ),
        maximum_center_magnitude=int(np.abs(centers).max(initial=0)),
    )
    if header:
        stats.update(
            endpoint_provider="current-range-header",
            additional_header_fp32_divisions=int(old.coarse.steps.size),
            reused_lower_header_quotients=int(old.coarse.steps.size),
            header_fine_integer_queries=int(2 * old.coarse.steps.size),
            proposed_extra_saturating_counter_bits_per_live_row=6,
            endpoint_degree_counter_saturation=5,
            maximum_endpoint_counter=int(
                max(lower_degree.max(initial=0), upper_degree.max(initial=0))
            ),
            endpoint_header_reference_bytes=int(2 * old.coarse.steps.size * 4),
        )
    if extra_coarse_center:
        stats.update(
            additional_coarse_center_refined_rows=int(use_extra.sum()),
            coarse_center_extra_header_divisions=0,
            coarse_center_extra_value_queries=0,
            coarse_center_boundary_test_values=int(values.size),
            coarse_center_extra_saturating_counter_bits_per_live_row=3,
            maximum_coarse_center_counter=int(extra_degree.max(initial=0)),
        )
    return Selected(
        low.astype(np.int8),
        high.astype(np.int8),
        centers,
        np.where(refined, old.fine.steps, old.coarse.steps).astype(np.float32),
        formats,
        refined,
        stats,
    )
