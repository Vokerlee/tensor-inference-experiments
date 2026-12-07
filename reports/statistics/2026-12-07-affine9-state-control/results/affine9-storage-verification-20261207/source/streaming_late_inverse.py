"""Known K-first F2 inverse with eight explicit FP32 result planes.

A provider writes one already scaled coordinate/K product into the supplied
temporary. Provider scratch is a separate required reservation. Neither this
numeric collector nor its capacity check proves ARG residency, bank service,
DMA overlap or accelerator timing. Verification scans are offline work.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Geometry:
    groups: int
    windows: int
    provider_scratch_bytes: int
    result_budget_bytes: int = 2 * 1024**2

    def __post_init__(self):
        if (
            any(
                type(value) is not int or value < 1
                for value in (self.groups, self.windows, self.result_budget_bytes)
            )
            or self.windows % 4
            or type(self.provider_scratch_bytes) is not int
            or self.provider_scratch_bytes < 0
        ):
            raise ValueError(
                "positive groups, complete four-window tiles and declared result scratch required"
            )
        if self.reserved_bytes > self.result_budget_bytes:
            raise ValueError(
                "collector and declared provider scratch exceed result budget"
            )

    @property
    def plane_bytes(self):
        return self.windows * 128 * 4

    @property
    def reserved_bytes(self):
        return 8 * self.plane_bytes + self.provider_scratch_bytes


class LateInverse:
    def __init__(self, geometry):
        self.geometry = geometry
        self.storage = np.empty((8, geometry.windows, 128), np.float32)
        self.state = "new"
        self.work = dict(
            provider_calls=0,
            provider_values_checked=0,
            k_fp32_additions=0,
            inverse_fp32_additions=0,
        )

    def consume(self, provider):
        if self.state != "new" or not callable(provider):
            raise ValueError("a new collector and callable in-place provider required")
        self.state = "running"
        spatial = self.storage[:4].reshape(2, 2, self.geometry.windows, 128)
        a, b, accumulated, current = self.storage[4:]
        try:
            for column in range(4):
                for row in range(4):
                    for group in range(self.geometry.groups):
                        current.fill(np.nan)  # Offline provider-coverage check.
                        provider(row, column, group, current)
                        if not np.isfinite(current).all():
                            raise ValueError(
                                "provider must fill the complete finite FP32 product"
                            )
                        self.work["provider_calls"] += 1
                        self.work["provider_values_checked"] += current.size
                        if group == 0:
                            accumulated[:] = current
                        else:
                            np.add(accumulated, current, out=accumulated)
                            self.work["k_fp32_additions"] += accumulated.size
                    if row == 0:
                        a[:] = accumulated
                    elif row == 1:
                        np.add(a, accumulated, out=a)
                        b[:] = accumulated
                        self.work["inverse_fp32_additions"] += a.size
                    elif row == 2:
                        np.add(a, accumulated, out=a)
                        np.subtract(b, accumulated, out=b)
                        self.work["inverse_fp32_additions"] += 2 * a.size
                    else:
                        np.subtract(b, accumulated, out=b)
                        self.work["inverse_fp32_additions"] += b.size
                for y, value in enumerate((a, b)):
                    if column < 3:
                        if column == 0:
                            spatial[y, 0] = value
                        else:
                            np.add(spatial[y, 0], value, out=spatial[y, 0])
                            self.work["inverse_fp32_additions"] += value.size
                    if column > 0:
                        if column == 1:
                            spatial[y, 1] = value
                        else:
                            np.subtract(spatial[y, 1], value, out=spatial[y, 1])
                            self.work["inverse_fp32_additions"] += value.size
            if not np.isfinite(spatial).all():
                raise ValueError("FP32 inverse overflow")
        except Exception:
            self.state = "failed"
            raise
        self.state = "complete"

    def finish(self):
        """Return a read-only arena view, not an unaccounted output copy."""
        if self.state != "complete":
            raise ValueError("all provider products must complete before output")
        view = (
            self.storage[:4]
            .reshape(2, 2, self.geometry.windows, 128)
            .transpose(2, 3, 0, 1)
        )
        view.setflags(write=False)
        return view

    def summary(self):
        return dict(
            state=self.state,
            collector_planes=8,
            collector_arena_bytes=self.storage.nbytes,
            declared_provider_scratch_bytes=self.geometry.provider_scratch_bytes,
            result_reserved_bytes=self.geometry.reserved_bytes,
            external_output_commit_bytes=4 * self.geometry.plane_bytes,
            **self.work
        )
