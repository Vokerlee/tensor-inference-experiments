"""Per-cohort live affine8 headers, reused only while source values are immutable.

The first visit observes the existing quantizer; later visits retain its exact
FP32 DIV/RNE contract. The initialization bitmap is offline verification state;
physical readiness follows the caller's complete first-panel schedule.
"""

import numpy as np

from common_k_precision import Source, encode


class CohortHeaders:
    def __init__(self, windows, groups):
        if any(type(x) is not int or x < 1 for x in (windows, groups)):
            raise ValueError("positive window and group counts required")
        self.steps = np.empty((16, windows, groups), np.float32)
        self.centers = np.empty((16, windows, groups), np.int16)
        self.valid = np.zeros((16, windows, groups), bool)
        self.closed = False
        self.work = dict(
            observed_rows=0,
            observed_values=0,
            header_write_bytes=0,
            encoder_header_read_bytes=0,
            receiver_header_read_bytes=0,
        )

    @property
    def retained_bytes(self):
        return self.steps.nbytes + self.centers.nbytes

    def _index(self, planes, window, group):
        if (
            self.closed
            or type(window) is not int
            or type(group) is not int
            or not 0 <= window < self.steps.shape[1]
            or not 0 <= group < self.steps.shape[2]
            or not planes
            or len(set(planes)) != len(planes)
            or any(type(p) is not int or p not in range(16) for p in planes)
        ):
            raise ValueError(
                "live headers and unique valid plane/window/group required"
            )
        return list(planes), window, group

    def observe(self, values, planes, window, group):
        key = self._index(planes, window, group)
        if self.valid[key].any():
            raise ValueError("cohort headers may be observed only once")
        if values.shape != (len(planes), 256):
            raise ValueError("one K256 row per plane required")
        source = encode(values[:, None, :], mode="zero-point8")
        self.steps[key] = source.steps[:, 0]
        self.centers[key] = source.centers[:, 0]
        self.valid[key] = True
        self.work["observed_rows"] += len(planes)
        self.work["observed_values"] += values.size
        self.work["header_write_bytes"] += 6 * len(planes)
        return source

    def _read(self, planes, window, group, usage):
        key = self._index(planes, window, group)
        if not self.valid[key].all():
            raise ValueError("read of uninitialized cohort headers")
        self.work[usage + "_header_read_bytes"] += 6 * len(planes)
        return self.steps[key], self.centers[key]

    def reencode(self, values, planes, window, group):
        if (
            not isinstance(values, np.ndarray)
            or values.dtype != np.float32
            or values.shape != (len(planes), 256)
            or not np.isfinite(values).all()
        ):
            raise ValueError("finite FP32 K256 rows required")
        steps, centers = self._read(planes, window, group, "encoder")
        # Same order as common_k_precision.encode: division, RNE, zero offset,
        # clamp, signed recoding. Reciprocal multiplication is not substituted.
        zero = 128 - centers
        unsigned = np.clip(np.rint(values / steps[:, None]) + zero[:, None], 0, 255)
        codes = (unsigned.astype(np.int16) - 128).astype(np.int32)
        return Source(codes[:, None, :], steps[:, None], centers[:, None])

    def receiver(self, plane, window, group):
        steps, centers = self._read((plane,), window, group, "receiver")
        return steps[0], centers[0]

    def finish(self):
        if self.closed or not self.valid.all():
            raise ValueError("all first-visit headers must exist before closing")
        self.closed = True
        return dict(
            **self.work,
            retained_header_bytes=self.retained_bytes,
            offline_initialization_bitmap_bytes=self.valid.nbytes
        )
