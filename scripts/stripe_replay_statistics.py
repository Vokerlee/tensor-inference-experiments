"""Preserve local errors and arithmetic-change cross terms, without outputs."""

import numpy as np

from array_evidence_audit import array_identity
from probe_spatial_digit_quality import error_record


def measure(outputs, reference, *, baseline_key="retained-late"):
    baseline = outputs[baseline_key]
    original_error = baseline.astype(np.float64) - reference
    original_sse = float(np.square(original_error).sum())
    records, arrays = [], {}
    for key, value in outputs.items():
        metrics, per_region = error_record(value, reference)
        delta = value.astype(np.float64) - baseline
        delta_region = np.square(delta).sum((1, 2, 3))
        cross_region = (original_error * delta).sum((1, 2, 3))
        delta_sse = float(delta_region.sum())
        cross = float(cross_region.sum())
        assert np.isclose(
            metrics["sum_squared_error"],
            original_sse + delta_sse + 2 * cross,
            rtol=1e-10,
            atol=1e-20,
        )
        records.append(
            dict(
                key=key,
                output_identity=array_identity(value),
                metrics=metrics,
                delta=dict(
                    sum_squared_delta=delta_sse,
                    error_delta_cross_sum=cross,
                    rmse=float(np.sqrt(delta_sse / value.size)),
                    relative_to_baseline_error=(
                        float(np.sqrt(delta_sse / original_sse))
                        if original_sse
                        else None
                    ),
                    maximum_absolute_delta=float(np.abs(delta).max(initial=0)),
                    different_word_bits=int(
                        np.count_nonzero(
                            value.view(np.uint32) != baseline.view(np.uint32)
                        )
                    ),
                    numerically_different_values=int(
                        np.count_nonzero(value != baseline)
                    ),
                ),
            )
        )
        arrays[key + "-region-sse"] = per_region
        arrays[key + "-region-delta-sse"] = delta_region
        arrays[key + "-region-error-delta-cross"] = cross_region
    return records, arrays
