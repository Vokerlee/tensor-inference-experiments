"""Classical fixed-direction projection as an ideal error-headroom control."""

from fractions import Fraction as F


def project(error, direction):
    raw = sum(int(v) ** 2 for v in error)
    norm = sum(int(v) ** 2 for v in direction)
    cross = sum(int(v) * int(b) for v, b in zip(error, direction, strict=True))
    coefficient = F(cross, norm) if norm else F()
    projected = F(raw) - cross * coefficient
    if not 0 <= projected <= raw:
        raise ValueError("invalid projection geometry")
    return coefficient, F(raw), projected, cross, norm
