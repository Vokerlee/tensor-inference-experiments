"""Guarded query metadata and continuous-box error bounds; no device model."""

from dataclasses import dataclass
from fractions import Fraction

from dyadic_error_profiles import ErrorProfile, merge, residual_word, singleton


def power(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def decode(word):
    if type(word) is not int or not 0 <= word <= 65535:
        raise ValueError("a BF16 bit word is required")
    magnitude = word & 32767
    exponent, fraction = divmod(magnitude, 128)
    if exponent == 255:
        raise ValueError("nonfinite metadata are outside the contract")
    result = fraction * power(-133) if not exponent else (128 + fraction) * power(exponent - 134)
    return -result if word & 32768 else result


def ceiling_exponent(value):
    value = Fraction(value)
    if value <= 0:
        raise ValueError("a positive scale argument is required")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if power(exponent) < value:
        exponent += 1
    return exponent


def checked_radius(value):
    if type(value) not in (int, Fraction) or value < 0:
        raise ValueError("use a nonnegative exact integer or fraction radius")
    return Fraction(value)


def source_gap_exponent(word):
    if type(word) is not int or not 0 <= word <= 65535:
        raise ValueError("a sixteen-bit source word is required")
    magnitude = word & 32767
    if magnitude >= 0x7F80 or 0 < magnitude < 0x0080:
        raise ValueError("source values must be normal BF16 or zero")
    if not magnitude:
        return -126
    exponent, fraction = divmod(magnitude, 128)
    return exponent - 134 - (fraction == 0 and exponent > 1)


@dataclass(frozen=True)
class GuardedProfile:
    base: ErrorProfile
    guard: int | None
    gap_exponent: int | None

    def __post_init__(self):
        if self.base.maximum:
            if (type(self.guard) is not int or not 0 <= self.guard < 0x7F80
                    or self.guard > self.base.errors[0]):
                raise ValueError("invalid finer error word")
        elif self.guard is not None:
            raise ValueError("zero profiles have no exponent window")
        if self.gap_exponent is not None and type(self.gap_exponent) is not int:
            raise ValueError("invalid minimum source-gap exponent")

    def response(self, exponent):
        if type(exponent) is not int:
            raise ValueError("an integer query exponent is required")
        if self.base.maximum and exponent == self.base.lower - 1:
            return self.guard
        return self.base.response(exponent)

    def as_dict(self):
        return dict(base=self.base.as_dict(), guard=self.guard, gap_exponent=self.gap_exponent)


def from_word(word, qmax=127):
    base = singleton(word, qmax)
    guard = residual_word(word, base.lower - 1) if base.maximum else None
    return GuardedProfile(base, guard, source_gap_exponent(word))


def combine(left, right):
    base = merge(left.base, right.base)
    guard = max(left.response(base.lower - 1), right.response(base.lower - 1)) if base.maximum else None
    gaps = [g for g in (left.gap_exponent, right.gap_exponent) if g is not None]
    return GuardedProfile(base, guard, min(gaps) if gaps else None)


def summarize(words, qmax=127):
    current = GuardedProfile(ErrorProfile(qmax, 0, ()), None, None)
    for word in words:
        current = combine(current, from_word(word, qmax))
    return current


def envelope(profile, radius, q=None, *, unguarded=False):
    radius = checked_radius(radius)
    q = profile.base.code_bound if q is None else q
    if type(q) is not int or not 1 <= q <= profile.base.code_bound:
        raise ValueError("the query code bound must fit the declared maximum")
    maximum = decode(profile.base.maximum)
    lower_exponent = None
    queries = 0
    guard_used = False
    if maximum <= radius:
        best, reason = Fraction(0), "contains-zero"
    else:
        lower_exponent = ceiling_exponent((maximum - radius) / q)
        if maximum <= 2 * radius:
            best, reason = Fraction(0), "half-step-forces-zero"
        elif unguarded and lower_exponent < profile.base.lower:
            if profile.base.code_bound != 127:
                raise ValueError("unguarded query does not retain the needed error")
            best, reason = Fraction(0), "bf16-qmax127-quantum"
        else:
            response = profile.base.response(lower_exponent) if unguarded else profile.response(lower_exponent)
            best = max(Fraction(0), decode(response) - radius)
            reason = "stored-response"
            guard_used = lower_exponent == profile.base.lower - 1
            queries += 1
    upper_exponent = None
    worst = Fraction(0)
    if maximum + radius:
        upper_exponent = ceiling_exponent((maximum + radius) / q)
        worst = min(power(upper_exponent - 1), decode(profile.base.response(upper_exponent)) + radius)
        queries += 1
    return dict(best=best, upper=worst, upper_exact=bool(q % 2),
                lower_exponent=lower_exponent, upper_exponent=upper_exponent,
                lower_reason=reason, guard_used=guard_used, response_queries=queries)


def actual_error(values, q):
    values = tuple(Fraction(v) for v in values)
    maximum = max(map(abs, values), default=Fraction(0))
    if not maximum:
        return Fraction(0)
    step = power(ceiling_exponent(maximum / q))
    return max(abs(v - round(v / step) * step) for v in values)


def minimum_witness(words, radius, q):
    """Diagnostic source reconstruction, not part of the metadata-only observer."""
    radius = checked_radius(radius)
    values = tuple(decode(word) for word in words)
    maximum = max(map(abs, values), default=Fraction(0))
    if maximum <= radius:
        return tuple(Fraction(0) for _ in values)
    step = power(ceiling_exponent((maximum - radius) / q))
    endpoint = q * step
    result = []
    for value in values:
        if abs(value) > endpoint:
            result.append(endpoint if value > 0 else -endpoint)
        else:
            target = round(value / step) * step
            movement = min(radius, abs(target - value))
            result.append(value + movement if target > value else value - movement)
    return tuple(result)


def finite_identity_error(profile, radius, q=None):
    radius = checked_radius(radius)
    if profile.gap_exponent is None or radius >= power(profile.gap_exponent):
        return None
    q = profile.base.code_bound if q is None else q
    if type(q) is not int or not 1 <= q <= profile.base.code_bound:
        raise ValueError("the query code bound must fit the declared maximum")
    if not profile.base.maximum:
        return Fraction(0)
    exponent = ceiling_exponent(decode(profile.base.maximum) / q)
    return decode(profile.base.response(exponent))
