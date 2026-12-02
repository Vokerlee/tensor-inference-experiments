"""Exact Cook--Toom controls for published interpolation-point families.

This is standard polynomial interpolation, not a new convolution algorithm.
NOVA (arXiv:2512.18453v1) motivates comparing prepared rational/dyadic points;
the identity is checked independently of its reported conditioning or accuracy.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import prod


def polynomial(roots):
    coefficients = [Fraction(1)]
    for root in roots:
        result = [Fraction(0)] * (len(coefficients) + 1)
        for degree, value in enumerate(coefficients):
            result[degree] -= root * value
            result[degree + 1] += value
        coefficients = result
    return coefficients


@dataclass(frozen=True)
class RationalTransforms:
    input: tuple
    weight: tuple
    output: tuple

    @property
    def tile(self):
        return len(self.output)

    @property
    def extent(self):
        return len(self.input[0])

    @property
    def rank(self):
        return len(self.input)

    def verify(self):
        """Exhaustive exact bilinear tensor identity, including infinity."""
        for output in range(self.tile):
            for tap in range(3):
                for source in range(self.extent):
                    value = sum(
                        self.output[output][plane]
                        * self.weight[plane][tap]
                        * self.input[plane][source]
                        for plane in range(self.rank)
                    )
                    if value != int(source == output + tap):
                        raise ValueError("exact valid-correlation identity failed")
        return self.tile * 3 * self.extent

    def torch(self, *, dtype, device="cpu"):
        import torch
        from winograd_reference import Transforms

        return Transforms(
            *(
                torch.tensor(
                    [[float(value) for value in row] for row in matrix],
                    dtype=dtype,
                    device=device,
                )
                for matrix in (self.input, self.weight, self.output)
            )
        )

    def metadata(self):
        """Naive separable-stage counts; no CSE, pipelining or chip-cost claim."""
        stages = {}
        for name in ("input", "weight", "output"):
            matrix = getattr(self, name)
            nonzero = [value for row in matrix for value in row if value]
            powers = sum(
                abs(value.numerator) & (abs(value.numerator) - 1) == 0
                and value.denominator & (value.denominator - 1) == 0
                for value in nonzero
                if abs(value) != 1
            )
            stages[name] = {
                "coefficients": [[str(value) for value in row] for row in matrix],
                "row_additions_without_cse": sum(
                    max(sum(bool(value) for value in row) - 1, 0) for row in matrix
                ),
                "nonunit_power_of_two_coefficients": powers,
                "other_nonunit_coefficients": sum(abs(value) != 1 for value in nonzero)
                - powers,
                "maximum_row_l1": str(
                    max(sum(abs(value) for value in row) for row in matrix)
                ),
            }
        return {"exact_identity_entries": self.verify(), "stages": stages}


def construct(tile, points):
    """Valid r=3 filtering, finite points followed by the infinity coordinate.

    Finite B rows are coefficients of the product of all other linear factors;
    the infinity row is the full polynomial. G evaluates the three-tap filter
    with derivative denominators, and A evaluates output monomials. Floats are
    rejected so that an intended simple rational cannot silently change.
    """
    if tile not in (2, 4, 6, 8) or len(points) != tile + 1:
        raise ValueError("tile2/4/6/8 requires tile+1 finite points")
    if any(isinstance(value, (float, bool)) for value in points):
        raise ValueError("use integers, rational strings or Fraction points")
    points = tuple(Fraction(value) for value in points)
    if len(set(points)) != len(points):
        raise ValueError("distinct finite interpolation points required")
    inputs, weights = [], []
    for index, point in enumerate(points):
        others = points[:index] + points[index + 1 :]
        inputs.append(tuple(polynomial(others) + [Fraction(0)]))
        denominator = prod(point - other for other in others)
        weights.append(tuple(point**degree / denominator for degree in range(3)))
    inputs.append(tuple(polynomial(points)))
    weights.append((Fraction(0), Fraction(0), Fraction(1)))
    output = tuple(
        tuple(point**degree for point in points) + (Fraction(degree == tile - 1),)
        for degree in range(tile)
    )
    result = RationalTransforms(tuple(inputs), tuple(weights), output)
    result.verify()
    return result


F4_FAMILIES = {
    "standard": (0, 1, -1, 2, -2),
    "nova-dyadic": (0, "3/4", "-3/4", "5/4", "-5/4"),
    "nova-rational": (0, "5/6", "-5/6", "7/6", "-7/6"),
}
