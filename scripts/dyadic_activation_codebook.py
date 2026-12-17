"""Exact E4M3FN and E2M1 encodings with a covering power-of-two packet scale."""

from bisect import bisect_left
from dataclasses import dataclass


@dataclass(frozen=True)
class DyadicCodebook:
    codes: tuple[int, ...]
    fraction_bits: int

    def cover(self, maximum):
        """Exponent of the smallest scale covering a positive input peak."""
        if maximum == 0:
            return -self.fraction_bits
        power = maximum.bit_length() - self.codes[-1].bit_length()
        if (maximum << max(0, -power)) > (self.codes[-1] << max(0, power)):
            power += 1
        return power

    def codes_on_lattice(self, values, shift, common):
        numbers = tuple(value << (shift + common) for value in self.codes)
        result = []
        for raw in values:
            magnitude = abs(raw) << common
            right = bisect_left(numbers, magnitude)
            assert right < len(numbers)
            lower = max(0, right - 1)
            lo, hi = magnitude - numbers[lower], numbers[right] - magnitude
            code = right if hi < lo or (hi == lo and right % 2 == 0) else lower
            result.append((-1 if raw < 0 else 1) * numbers[code])
        return tuple(result)

    def signed_cells(self, raw, decoded, spans, signs, common, symmetric_peak=False):
        """Bounds on signed residuals on the given lattice, with exact tie rules."""
        lower, upper = [], []
        for start, stop in spans:
            extent = (min(raw[start:stop]), max(raw[start:stop]))
            peak = max(abs(value) for value in extent)
            if symmetric_peak:
                extent = (-peak, peak)
            source_peak = peak >> common
            shift = self.cover(source_peak) + common
            assert shift >= 0
            positive = tuple(code << shift for code in self.codes)
            levels = tuple(-value for value in reversed(positive[1:])) + positive
            parity = {value: index % 2 for index, value in enumerate(positive)}
            for code, sign, original in zip(decoded[start:stop], signs[start:stop], raw[start:stop], strict=True):
                index = bisect_left(levels, code)
                assert levels[index] == code
                odd = parity[abs(code)]
                lo, hi = extent
                if index > 0:
                    midpoint = levels[index - 1] + code
                    lo = max(lo, -(-midpoint // 2) + int(odd and midpoint % 2 == 0))
                if index < len(levels) - 1:
                    midpoint = code + levels[index + 1]
                    hi = min(hi, midpoint // 2 - int(odd and midpoint % 2 == 0))
                # A floating zero retains the sign of a nonzero input
                # even when its decoded numerical value is zero.
                if code == 0:
                    if original < 0:
                        hi = min(hi, -(1 << common))
                    else:
                        lo = max(lo, 0)
                endpoints = (int(sign) * (code - lo), int(sign) * (code - hi))
                lower.append(min(endpoints))
                upper.append(max(endpoints))
        return lower, upper

    def packet_row(self, raw, spans):
        """Decoded values and common binary exponent of the integer lattice.

        For each packet the returned shift of an integer codebook entry
        is its selected scale exponent minus the codebook fractional bits.
        The source and reconstructed row share the returned denominator.
        """
        packets = tuple(raw[a:b] for a, b in spans)
        shifts = tuple(self.cover(max(map(abs, row))) for row in packets)
        common = max(0, -min(shifts))
        encoded = tuple(value for row, shift in zip(packets, shifts, strict=True)
                        for value in self.codes_on_lattice(row, shift, common))
        return encoded, common, tuple(shift + self.fraction_bits for shift in shifts)


# Positive encodings in ascending code order, in units of 2**-9.
# The terminal nonfinite E4M3FN code is excluded.
E4M3FN = DyadicCodebook(tuple(
    mantissa if exponent == 0 else (8 + mantissa) << (exponent - 1)
    for exponent in range(16)
    for mantissa in range(8 if exponent < 15 else 7)
), 9)

# E2M1 codes in units of 2**-1.
E2M1 = DyadicCodebook((0, 1, 2, 3, 4, 6, 8, 12), 1)
