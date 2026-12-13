"""Exact whole-block maximum-error queries for normal BF16 source words.

Profiles answer covering binary-scale queries; they do not reconstruct operands.
All values are integer bit words, including subnormal error metadata.
"""

from dataclasses import dataclass


def _code_bound(value):
    if type(value) is not int or not 1 <= value <= 127:
        raise ValueError("code magnitude must be an integer in 1..127")
    return value


def _magnitude(word, *, source=False):
    if type(word) is not int or not 0 <= word <= 0xFFFF:
        raise ValueError("expected a sixteen-bit BF16 word")
    magnitude = word & 0x7FFF
    if magnitude >= 0x7F80:
        raise ValueError("nonfinite words are outside the contract")
    if source and 0 < magnitude < 0x0080:
        raise ValueError("subnormal source words are outside the contract")
    return magnitude


def covering_exponent(maximum, code_bound):
    """Least a with maximum <= code_bound * 2**a, for nonzero normal M."""
    code_bound = _code_bound(code_bound)
    magnitude = _magnitude(maximum, source=True)
    if maximum != magnitude or not magnitude:
        raise ValueError("a positive normal maximum is required")
    significand = 128 + (magnitude & 127)
    shift = 0
    while code_bound << shift < significand:
        shift += 1
    return (magnitude >> 7) - 134 + shift


def exponent_window(maximum, code_bound):
    lower = covering_exponent(maximum, code_bound)
    significand = 128 + (maximum & 127)
    upper = (maximum >> 7) - 134 + 8 + (significand != 128)
    return lower, upper


def _encoded_magnitude(significand, exponent):
    """Encode a nonnegative at-most-eight-bit integer times a binary power."""
    if not significand:
        return 0
    leading = significand.bit_length() - 1
    unbiased = exponent + leading
    if unbiased < -126:
        return significand << (exponent + 133)
    return ((unbiased + 127) << 7) | ((significand << (7 - leading)) - 128)


def residual_word(source, exponent):
    """Exact absolute distance to a binary grid; no floating operation or FTZ."""
    magnitude = _magnitude(source, source=True)
    if type(exponent) is not int:
        raise ValueError("the grid exponent must be an integer")
    if not magnitude:
        return 0
    significand = 128 + (magnitude & 127)
    source_exponent = (magnitude >> 7) - 134
    shift = exponent - source_exponent
    if shift <= 0:
        return 0
    if shift >= 9:
        return magnitude
    spacing = 1 << shift
    remainder = significand & (spacing - 1)
    return _encoded_magnitude(min(remainder, spacing - remainder), source_exponent)


@dataclass(frozen=True)
class ErrorProfile:
    """Canonical maximum-error response on a bounded active exponent window."""

    code_bound: int
    maximum: int
    errors: tuple[int, ...]

    def __post_init__(self):
        _code_bound(self.code_bound)
        magnitude = _magnitude(self.maximum, source=True)
        if self.maximum != magnitude or type(self.errors) is not tuple:
            raise ValueError("use a positive magnitude and an immutable error tuple")
        expected = 0
        if magnitude:
            lower, upper = exponent_window(magnitude, self.code_bound)
            expected = upper - lower
        if len(self.errors) != expected:
            raise ValueError("the canonical exponent window is incomplete")
        previous = 0
        for word in self.errors:
            if _magnitude(word) != word or not previous <= word <= magnitude:
                raise ValueError("error words must be finite nondecreasing magnitudes")
            previous = word

    @property
    def lower(self):
        return exponent_window(self.maximum, self.code_bound)[0] if self.maximum else None

    @property
    def upper(self):
        return exponent_window(self.maximum, self.code_bound)[1] if self.maximum else None

    def response(self, exponent):
        if type(exponent) is not int:
            raise ValueError("the query exponent must be an integer")
        if not self.maximum:
            return 0
        if exponent < self.lower:
            raise ValueError("this profile does not support a finer query")
        if exponent >= self.upper:
            return self.maximum
        return self.errors[exponent - self.lower]

    def as_dict(self):
        return dict(code_bound=self.code_bound, maximum=self.maximum,
                    lower=self.lower, upper=self.upper, errors=list(self.errors))


def singleton(source, code_bound=127):
    code_bound = _code_bound(code_bound)
    maximum = _magnitude(source, source=True)
    if not maximum:
        return ErrorProfile(code_bound, 0, ())
    lower, upper = exponent_window(maximum, code_bound)
    return ErrorProfile(code_bound, maximum,
                        tuple(residual_word(source, a) for a in range(lower, upper)))


def merge(left, right):
    if not isinstance(left, ErrorProfile) or not isinstance(right, ErrorProfile):
        raise ValueError("merge needs two error profiles")
    if left.code_bound != right.code_bound:
        raise ValueError("profiles must use the same declared maximum code magnitude")
    maximum = max(left.maximum, right.maximum)
    if not maximum:
        return ErrorProfile(left.code_bound, 0, ())
    lower, upper = exponent_window(maximum, left.code_bound)
    return ErrorProfile(left.code_bound, maximum,
                        tuple(max(left.response(a), right.response(a))
                              for a in range(lower, upper)))


def summarize(sources, code_bound=127):
    result = ErrorProfile(_code_bound(code_bound), 0, ())
    for source in sources:
        result = merge(result, singleton(source, code_bound))
    return result
