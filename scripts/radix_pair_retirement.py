"""One-row radix256 retirement through a K256/N128 FP32 output interface.

Each INT8 dot is an exact integer in FP32: sum(abs(products)) <=2**22.
Scaling the high dot by256 is exact. One IEEE nearest-even FP32 addition
therefore equals rounding the exact integer low+256*high once. Scale factors
must be applied AFTER this merge. This is established rounding arithmetic,
not a new quantization algorithm or a guarantee for non-IEEE backends.
"""

import numpy as np


def checked_dot(values, outputs):
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.float32
        or values.shape != (outputs,)
        or not values.flags.c_contiguous
        or not values.flags.writeable
        or not np.isfinite(values).all()
        or np.any(np.abs(values) > 2**22)
        or not np.equal(values, np.rint(values)).all()
    ):
        raise ValueError(
            "a writable integral finite FP32 N-vector within +/-2**22 is required"
        )


class RadixPairRetirement:
    """Low then high, with strict in-order consume-before-reuse semantics.

    One extra N*4-byte low register is owned here; the current writable result
    vector is caller-owned and already belongs to the matrix-output interface.
    Completed outputs are borrowed views and must be consumed before buffer
    reuse. Metadata/control and any asynchronous queue remain additional.
    Missing digit masks introduce exact zeros; masks do not hide dot work.
    """

    def __init__(self, outputs=128):
        if type(outputs) is not int or not 1 <= outputs <= 128:
            raise ValueError("one positive N128 panel is required")
        self.outputs = outputs
        self.low = np.empty(outputs, np.float32)
        self.pending = 0
        self.has_low = False

    @property
    def retained_partial_bytes(self):
        return self.low.nbytes

    def start(self, presence):
        if self.pending:
            raise ValueError("finish the current row before starting another")
        if type(presence) is not int or presence not in (0, 1, 2, 3):
            raise ValueError("a two-bit low/high presence mask is required")
        self.pending = presence
        self.has_low = False
        if not presence:
            self.low.fill(0)
            return self.low.view()
        return None

    def push(self, part, values):
        expected = 0 if self.pending & 1 else 1
        if not self.pending or type(part) is not int or part != expected:
            raise ValueError("low then high results must match the pending mask")
        checked_dot(values, self.outputs)
        if np.shares_memory(values, self.low):
            raise ValueError("incoming result must not alias the retained low register")
        self.pending &= ~(1 << part)
        if part == 0 and self.pending:
            self.low[:] = values
            self.has_low = True
            return None
        if part == 1:
            np.ldexp(values, 8, out=values)
            # A high-only row has no low contribution.
            if self.has_low:
                np.add(values, self.low, out=values)
        values[values == 0] = 0  # Canonical integer zero, including signed-zero dots.
        self.has_low = False
        return values
