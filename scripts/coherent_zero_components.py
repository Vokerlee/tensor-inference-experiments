"""Sufficient zero proofs from existing real-product support, without new dots.

A-B is zero if both products are absent. C-A-B is zero if all three are
absent. Cancellation of nonzero products is deliberately not inferred.
"""


def known_zero(support):
    if (
        len(support) not in (1, 3)
        or not support[0]
        or any(
            len(piece) != len(support[0])
            or any(type(value) is not bool for value in piece)
            for piece in support
        )
    ):
        raise ValueError("one or three typed product-support rows required")
    if len(support) == 1:
        return (tuple(not value for value in support[0]),)
    real = tuple(not a and not b for a, b in zip(support[0], support[1], strict=True))
    imaginary = tuple(not any(row) for row in zip(*support, strict=True))
    return real, imaginary
