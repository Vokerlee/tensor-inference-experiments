"""Optional offline proof hashes; not statistics computed by target hardware."""

import numpy as np

from array_evidence_audit import array_identity


def identify_rows(codes, steps):
    if (
        codes.ndim != 3
        or min(codes.shape) < 1
        or codes.dtype.kind != "i"
        or steps.shape not in ((codes.shape[1],), codes.shape[:2])
    ):
        raise ValueError(
            "piece/region/K integer codes and matching source steps required"
        )
    scales = np.broadcast_to(steps, codes.shape[:2])
    return [
        dict(codes=array_identity(codes[:, row]), steps=array_identity(scales[:, row]))
        for row in range(codes.shape[1])
    ]
