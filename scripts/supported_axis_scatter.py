"""Executed support-aware inverse, with optional reused live scale products.

No product or output error selects support: flags come from source/weight codes.
The sequential path elides known zeros without reassociation. It validates a
finite no-underflow positive-zero native-dot domain; it is not a universal
IEEE transformation. Precombined scale additionally changes FP32 association.
"""

import numpy as np

from axis_scaled_scatter import AxisScaledScatter


class SupportedAxisScatter(AxisScaledScatter):
    def __init__(self, *, precombine=False, **shape):
        super().__init__(**shape)
        if type(precombine) is not bool:
            raise ValueError("explicit precombined scale mode required")
        self.precombine = precombine
        self.vertical_live = np.zeros((2, self.windows), bool)
        self.spatial_live = np.zeros((self.windows, 2, 2), bool)
        self.scale_scratch = np.empty(self.outputs, np.float32) if precombine else None
        self.assignments = self.negations = self.reused_scales = (
            self.scale_fallbacks
        ) = 0

    @staticmethod
    def _no_underflow(before, after):
        # Offline numerical-domain validation; not a free hardware observer.
        if np.any((before != 0) & (after == 0)):
            raise ValueError("support-elision proof excludes scaling underflow to zero")

    def _scale(self, value, plane, window, active):
        result = super()._scale(value, plane, window, active)
        self._no_underflow(value, result)
        return result

    def _first(self, destination, value, negative):
        if negative:
            np.negative(value, out=destination)
            # 0 - (+0) is +0 under nearest-even, unlike a raw sign-bit flip.
            destination[destination == 0] = np.float32(0)
            self.negations += 1
        else:
            destination[:] = value
        self.assignments += 1

    def _horizontal(self, group, column, window, row, value):
        for x in range(2):
            if (x == 0 and column == 3) or (x == 1 and column == 0):
                continue
            negative = x == 1 and column >= 2
            target = self.spatial[window, :, row, x]
            if not self.spatial_live[window, row, x]:
                self._first(target, value, negative)
                self.spatial_live[window, row, x] = True
            else:
                operation = np.subtract if negative else np.add
                operation(target, value, out=target)
                self.scalar_additions += self.outputs

    def _prepare_scale(self, column, window):
        with np.errstate(over="ignore", under="ignore"):
            np.multiply(
                self.source_steps[column, window],
                self.weight_steps[column],
                out=self.scale_scratch,
            )
        self.source_scale_multiplies += self.outputs
        if not np.isfinite(self.scale_scratch).all() or np.any(self.scale_scratch <= 0):
            # Count the failed formation as well as both fallback scalings.
            # A deployed path needs the corresponding exception flags/selector.
            self.scale_fallbacks += 1
            return False
        self.reused_scales += 1
        return True

    def push(self, group, column, coordinate, window, value):
        self._check_push(group, column, coordinate, window, value)
        if np.any(np.signbit(value[value == 0])):
            raise ValueError("native integer-dot zeros must be positive FP32 zero")
        active = self._active(coordinate, column, window)
        if not active and np.any(value):
            raise ValueError("known-zero code support disagrees with product")
        if coordinate == window == 0:
            self.vertical_live.fill(False)
        shared = self.share[column, window]
        if active:
            current = (
                value
                if shared
                else self._scale(value, 4 * coordinate + column, window, True)
            )
            for row, used in enumerate((coordinate < 3, coordinate > 0)):
                if not used:
                    continue
                target = self.vertical[row, window]
                negative = row == 1 and coordinate >= 2
                if not self.vertical_live[row, window]:
                    self._first(target, current, negative)
                    self.vertical_live[row, window] = True
                else:
                    operation = np.subtract if negative else np.add
                    operation(target, current, out=target)
                    self.scalar_additions += self.outputs
        if coordinate == 3:
            live = self.vertical_live[:, window]
            combine = bool(shared and self.precombine and live.all())
            if combine:
                combine = self._prepare_scale(column, window)
            for row in range(2):
                if not live[row]:
                    continue
                vertical = self.vertical[row, window]
                if shared:
                    self.maximum_unscaled_vertical = max(
                        self.maximum_unscaled_vertical,
                        float(np.abs(vertical).max(initial=0)),
                    )
                    if combine:
                        scaled = vertical * self.scale_scratch
                        if not np.isfinite(scaled).all():
                            raise ValueError("combined scale exceeded finite FP32")
                        self._no_underflow(vertical, scaled)
                        self.scale_vectors += 1
                        self.weight_scale_multiplies += self.outputs
                        vertical = scaled
                    else:
                        vertical = self._scale(vertical, column, window, True)
                self._horizontal(group, column, window, row, vertical)
        self.calls += 1

    def finish(self):
        if self.calls != self.groups * 16 * self.windows:
            raise ValueError("all contributions required before zero synthesis")
        for m, row, x in np.argwhere(~self.spatial_live):
            self.spatial[m, :, row, x] = np.float32(0)
        return super().finish()

    def report(self):
        return dict(
            **super().report(),
            first_assignment_vectors=self.assignments,
            leading_negation_vectors=self.negations,
            reused_scale_vectors=self.reused_scales,
            scale_exception_fallbacks=self.scale_fallbacks,
            scale_temporary_bytes=self.scale_scratch.nbytes if self.precombine else 0,
            support_reference_bytes=self.vertical_live.nbytes
            + self.spatial_live.nbytes,
            supported_scope="Executed known-code-zero inverse in original term order. First-copy, leading-negation/zero-canonicalization, support metadata and optional scale exception selection remain paid. Sequential equality excludes scaling underflow and negative-zero native products. Precombined scale is a separate FP32 reassociation, not bitwise equivalence or physical cycle/energy proof.",
        )
