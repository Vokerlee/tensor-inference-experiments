"""RGB reconstruction and temporal-difference fidelity, distinct from perception."""

import numpy as np

from report_winograd import scalar_metrics


def quality(images, pixels, native):
    if pixels.ndim == 4:
        pixels = pixels[None]
    if (images.ndim != 5 or images.shape[-1] != 3 or min(images.shape) < 1
            or images.shape != native.shape or images.shape != pixels.shape
            or pixels.dtype != np.uint8 or not np.isfinite(images).all()
            or not np.isfinite(native).all()):
        raise ValueError("finite matching NTHWC RGB images/native and uint8 original pixels required")
    reference = pixels.astype(np.float64) / 255
    temporal = None
    if images.shape[1] > 1:
        temporal = scalar_metrics(np.diff(images.astype(np.float64), axis=1),
                                  np.diff(native.astype(np.float64), axis=1))
    return {"vs_input": scalar_metrics(images, reference),
            "vs_native": scalar_metrics(images, native),
            "temporal_delta_vs_native": temporal}
