"""Published real SFC-4 control (He et al., ICML 2024, Appendix A, Eq.18).

Seven real products per axis yield49 per4x4 output region. The paper's46
product Hermitian optimization is not implemented. This is a comparator,
not a new identity, controller, calibrated model or performance claim.
"""

from fractions import Fraction

from rational_winograd import RationalTransforms


def sfc4():
    inputs = (
        (0, 1, 1, 1, 1, 0),
        (0, -1, 1, -1, 1, 0),
        (0, 1, -1, -1, 1, 0),
        (0, 0, -1, 0, 1, 0),
        (0, 1, 0, -1, 0, 0),
        (1, 0, 0, 0, -1, 0),
        (0, -1, 0, 0, 0, 1),
    )
    weights = (
        (1, 1, 1),
        (1, -1, 1),
        (1, -1, -1),
        (1, 0, -1),
        (0, -1, 0),
        (1, 0, 0),
        (0, 0, 1),
    )
    output_transpose = (
        (1, 1, 1, 1),
        (1, -1, 1, -1),
        (0, 2, 0, -2),
        (2, -2, -2, 2),
        (-2, -2, 2, 2),
        (4, 0, 0, 0),
        (0, 0, 0, 4),
    )
    result = RationalTransforms(
        tuple(tuple(Fraction(value) for value in row) for row in inputs),
        tuple(tuple(Fraction(value) for value in row) for row in weights),
        tuple(
            tuple(Fraction(value, 4) for value in row) for row in zip(*output_transpose)
        ),
    )
    result.verify()
    return result
