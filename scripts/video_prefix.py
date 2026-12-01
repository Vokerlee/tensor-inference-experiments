"""Non-vacuous same-shape numerical prefix checks for causal video replays."""

import numpy as np


def compare(original, modified, frames):
    if (original.ndim != 5 or original.shape != modified.shape or original.dtype != modified.dtype
            or not 0 < frames < original.shape[2]
            or not np.isfinite(original).all() or not np.isfinite(modified).all()):
        raise ValueError("matching finite NCTHW outputs with nonempty prefix and suffix required")
    prefix = original[:, :, :frames].tobytes() == modified[:, :, :frames].tobytes()
    suffix = original[:, :, frames:].tobytes() != modified[:, :, frames:].tobytes()
    if not prefix or not suffix:
        raise ValueError("unchanged prefix and changed suffix are both required")
    return {"prefix_frames": frames, "prefix_bit_identical": True, "suffix_changed": True,
            "changed_suffix_scalars": int(np.count_nonzero(original[:, :, frames:] != modified[:, :, frames:])),
            "maximum_suffix_difference": float(np.max(np.abs(original[:, :, frames:].astype(np.float64)
                                                              - modified[:, :, frames:]))) }
