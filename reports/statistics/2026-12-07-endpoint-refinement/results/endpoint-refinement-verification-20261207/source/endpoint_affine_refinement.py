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


def prepare(values):
    """Keep old admitted rows; try two anchored formats only on rejected rows.

    Formats: 0=coarse affine8, 1=old balanced fine, 2=lower endpoint,
    3=upper endpoint. Among newly admitted endpoint formats, smaller HIGH
    degree wins, with lower endpoint winning ties. This is a fixed rule,
    not a calibrated cost optimum. Selected fine values remain unchanged.
    """
    old = shared_prepare(values)
    fine = old.fine.codes
    active = np.any(values != 0, axis=-1)
    deferred = active & ~old.selection.refined
    lower = np.minimum(fine.min(axis=-1), 0)
    upper = np.maximum(fine.max(axis=-1), 0)
    legal = upper - lower <= 511
    lower_center = lower + 128
    upper_center = upper - 127
    lower_high = ((fine - lower_center[..., None] + 128) // 256).astype(np.int32)
    upper_high = ((fine - upper_center[..., None] + 128) // 256).astype(np.int32)
    lower_degree = np.count_nonzero(lower_high, axis=-1)
    upper_degree = np.count_nonzero(upper_high, axis=-1)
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
    full = np.where(
        refined[..., None],
        fine,
        old.coarse.codes.astype(np.int32) + old.coarse.centers[..., None],
    )
    low = full - centers[..., None].astype(np.int32) - 256 * high
    assert np.abs(high[anchor]).max(initial=0) <= 1
    assert low.min(initial=0) >= -128 and low.max(initial=0) <= 127
    assert np.count_nonzero(high, axis=-1).max(initial=0) <= 4
    stats = dict(
        shared_preparation=old.statistics,
        additional_endpoint_refined_rows=int(anchor.sum()),
        endpoint_format_histogram=np.bincount(formats.ravel(), minlength=4).tolist(),
        unrepresentable_anchor_rows=int((deferred & ~legal).sum()),
        deferred_rows=int(deferred.sum()),
        # Endpoints must be available before a deferred tail-count pass. Pay
        # their reductions on ALL rows during original carrier production;
        # whether a row is deferred is only known at the end of that pass.
        endpoint_reduction_integer_comparisons=int(
            2 * (values.shape[-1] - 1) * deferred.size
        ),
        endpoint_tail_comparisons=int(2 * values.shape[-1] * deferred.sum()),
        proposed_additional_carrier_read_bytes=int(
            ((12 * values.shape[-1] + 7) // 8) * deferred.sum()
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
    return Selected(
        low.astype(np.int8),
        high.astype(np.int8),
        centers,
        np.where(refined, old.fine.steps, old.coarse.steps).astype(np.float32),
        formats,
        refined,
        stats,
    )
