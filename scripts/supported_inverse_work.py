"""Ordered F2 inverse work from known zero support, without output oracles.

This is a symbolic action counter, not a numerically executed sparse inverse.
It preserves term order but omits known zero terms. Leading negations and first
assignments are counted separately; signed-zero/FP32 equivalence is not assumed.
"""

import numpy as np


class SupportedInverseWork:
    def __init__(self, windows, *, precombine=False):
        if type(windows) is not int or windows < 1 or type(precombine) is not bool:
            raise ValueError("positive window count and explicit scale mode required")
        self.windows = windows
        self.precombine = precombine
        self.live = np.zeros((2, 2, windows), bool)
        self.groups = 0
        self.counts = dict(
            array_vectors=0,
            inverse_add_vectors=0,
            leading_negation_vectors=0,
            first_assignment_vectors=0,
            source_scale_vectors=0,
            weight_or_retirement_scale_vectors=0,
            reused_scale_vectors=0,
            scale_temporary_bytes=512 if precombine else 0,
        )

    def group(self, active, share):
        if (
            active.dtype != bool
            or active.shape != (4, 4, self.windows)
            or share.dtype != bool
            or share.shape != (4, self.windows)
        ):
            raise ValueError("oriented i/j/M support and j/M mode flags required")
        self.counts["array_vectors"] += int(active.sum())
        for j in range(4):
            current = active[:, j]
            support = (current[:3], current[1:])
            vertical = [x.any(0) for x in support]
            for row, terms in enumerate(support):
                degree = terms.sum(0)
                self.counts["inverse_add_vectors"] += int(
                    np.maximum(degree - 1, 0).sum()
                )
                self.counts["first_assignment_vectors"] += int(vertical[row].sum())
                if row == 1:
                    # In P1-P2-P3, the first present term is negative unless P1
                    # is present. No cancellation or observed result is queried.
                    self.counts["leading_negation_vectors"] += int(
                        (vertical[row] & ~current[1]).sum()
                    )
                for x in range(2):
                    if (x == 0 and j == 3) or (x == 1 and j == 0):
                        continue
                    first = vertical[row] & ~self.live[row, x]
                    self.counts["inverse_add_vectors"] += int(
                        (vertical[row] & self.live[row, x]).sum()
                    )
                    self.counts["first_assignment_vectors"] += int(first.sum())
                    if x == 1 and j >= 2:
                        self.counts["leading_negation_vectors"] += int(first.sum())
                    self.live[row, x] |= vertical[row]
            early = current.sum(0)
            late = vertical[0].astype(int) + vertical[1]
            selected = share[j]
            reuse = selected & (late == 2) & self.precombine
            source = np.where(selected, np.where(reuse, 1, late), early)
            retire = np.where(selected, late, early)
            self.counts["source_scale_vectors"] += int(source.sum())
            self.counts["weight_or_retirement_scale_vectors"] += int(retire.sum())
            self.counts["reused_scale_vectors"] += int(reuse.sum())
        self.groups += 1

    def report(self):
        return dict(
            **self.counts,
            groups=self.groups,
            eager_inverse_add_vectors=(28 * self.groups - 4) * self.windows
            if self.groups
            else 0,
            known_zero_output_vectors=int((~self.live).sum()),
            retained_symbolic_support_bits=4 * self.windows,
            scope="Known code-zero support, dense prepared weight banks, original K/j order. A copy/leading negation is not assumed free. This is an action plan, not signed-zero-preserving sparse execution or physical service. Precombined scale changes FP32 association and uses an explicit512B transient vector.",
        )
