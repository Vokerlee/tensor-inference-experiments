"""Joint relative-error certificates from visible outputs and sound boxes."""

from dataclasses import dataclass
from itertools import product
from random import Random


@dataclass(frozen=True)
class Box:
    lo: int
    hi: int

    def contains(self, value):
        return self.lo <= value <= self.hi

    def scale(self, shift):
        return Box(self.lo << shift, self.hi << shift)


def reference_box(observed, error):
    """The signed input interval describes observed minus reference."""
    return Box(observed - error.hi, observed - error.lo)


def relu_box(box):
    return Box(max(0, box.lo), max(0, box.hi))


def difference(left, right):
    return Box(right.lo - left.hi, right.hi - left.lo)


def nearest_zero(box):
    return max(0, box.lo, -box.hi)


def risk_at(observed, reference, divisor):
    return ((observed - reference) * divisor)**2 - reference**2


def worst_endpoint(observed, reference, divisor):
    """Select the worse endpoint by the sign of a first-order difference."""
    direction = (divisor**2 - 1) * (reference.lo + reference.hi) - 2 * divisor**2 * observed
    return reference.hi if direction > 0 else reference.lo


def joint_risk(observed, reference, divisor):
    """Maximum of the exact relative-error residual on a reference box."""
    assert divisor >= 1
    total = 0
    for y, band in zip(observed, reference, strict=True):
        endpoint = worst_endpoint(y, band, divisor)
        delta = (y - endpoint) * divisor
        total += (delta - endpoint) * (delta + endpoint)
    return total


def minimum_joint_risk(outputs, errors, divisor):
    """Lower bound on the certificate score, before the result is available."""
    assert divisor >= 1
    total = 0
    for result, error in zip(outputs, errors, strict=True):
        # The maximum of two concave quadratics switches at this point.
        # Each active piece is minimized at a domain endpoint.
        switch_twice = -(divisor**2 - 1) * (error.lo + error.hi)
        candidates = [result.lo, result.hi]
        candidates.extend(x for x in (switch_twice // 2, ceil_ratio(switch_twice, 2)) if result.contains(x))
        def evaluate(candidate):
            return max((divisor * delta)**2 - (candidate - delta)**2 for delta in (error.lo, error.hi))
        total += min(map(evaluate, candidates))
    return total


def separate_risk(observed, reference, divisor):
    """Subtract the independently minimized reference energy."""
    err = sum(max(abs(y - band.lo), abs(y - band.hi))**2
              for y, band in zip(observed, reference, strict=True))
    energy = sum(nearest_zero(band)**2 for band in reference)
    return divisor**2 * err - energy


def ceil_ratio(n, d):
    return -(-n // d)


def compress_error(boxes, bits):
    """Enclose signed output errors in integers with one dyadic scale."""
    cap = (1 << (bits - 1)) - 1
    peak = max(max(abs(band.lo), abs(band.hi)) for band in boxes)
    shift = max(0, ceil_ratio(peak, cap).bit_length() - 1)
    if ceil_ratio(peak, 1 << shift) > cap:
        shift += 1
    step = 1 << shift
    compact = tuple(Box((band.lo // step) * step, ceil_ratio(band.hi, step) * step) for band in boxes)
    assert all(c.lo <= b.lo <= b.hi <= c.hi and max(abs(c.lo), abs(c.hi)) <= cap * step
               for b, c in zip(boxes, compact, strict=True))
    return compact, shift


def controls():
    checked = 0
    random = Random(741226)
    for count, divisor in product(range(1, 5), (1, 2, 4, 8, 16)):
        for _ in range(32):
            observed = tuple(random.randrange(-4, 5) for _ in range(count))
            reference = tuple(Box(low := random.randrange(-4, 5), low + random.randrange(6))
                              for _ in range(count))
            robust = joint_risk(observed, reference, divisor)
            assert robust == max(sum(risk_at(y, value, divisor)
                                     for y, value in zip(observed, corner, strict=True))
                                 for corner in product(*(range(box.lo, box.hi + 1) for box in reference)))
            assert robust <= separate_risk(observed, reference, divisor)
            checked += 1
    assert separate_risk((5,), (Box(4, 7),), 3) > 0
    assert joint_risk((5,), (Box(4, 7),), 3) < 0
    for _ in range(192):
        boxes = tuple(Box(low := random.randrange(-32768, 32768), low + random.randrange(1024))
                      for _ in range(8))
        for bits in (4, 8, 12):
            compact, _ = compress_error(boxes, bits)
            assert all(c.contains(b.lo) and c.contains(b.hi) for b, c in zip(boxes, compact, strict=True))
            checked += 1
    for _ in range(256):
        outputs = tuple(Box(low := random.randrange(-4, 5), low + random.randrange(8)) for _ in range(3))
        errors = tuple(Box(low := random.randrange(-4, 5), low + random.randrange(8)) for _ in range(3))
        divisor = random.choice((1, 2, 4, 8))
        direct = min(joint_risk(point, tuple(reference_box(y, err) for y, err in zip(point, errors, strict=True)),
                                divisor) for point in product(*(range(box.lo, box.hi + 1) for box in outputs)))
        assert minimum_joint_risk(outputs, errors, divisor) == direct
        checked += 1
    return checked
