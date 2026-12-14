"""Independent integer-only source rounding; no Fraction or candidate import."""

from audit_binary_filter_observer import IntegerNative, compare, require


class RatioNative(IntegerNative):
    def ratio(self, numerator, denominator):
        require(type(numerator) is int and type(denominator) is int and
                denominator > 0 and 0 <= numerator <= denominator, "Invalid source ratio")
        if numerator == 0:
            return 0
        leading = numerator.bit_length() - denominator.bit_length()
        below = numerator < (denominator << leading) if leading >= 0 else (numerator << -leading) < denominator
        if below:
            leading -= 1
        quantum = max(leading - self.precision + 1, 2 - self.bias - self.precision)
        top, bottom = ((numerator, denominator << quantum) if quantum >= 0
                       else (numerator << -quantum, denominator))
        quotient, remainder = divmod(top, bottom)
        twice = remainder << 1
        quotient += int(twice > bottom or (twice == bottom and quotient % 2 == 1))
        if quotient < self.hidden:
            return quotient
        highest = quotient.bit_length() - 1
        significand = quotient >> (highest - self.precision + 1)
        field = highest + quantum + self.bias
        return field * self.hidden + significand - self.hidden

    def source(self, count, index, encoder="division"):
        require(type(count) is int and count > 0 and type(index) is int and 0 <= index <= count,
                "Invalid count letter")
        if encoder == "division":
            return self.ratio(index, count)
        require(encoder == "reciprocal", "Unknown statistic encoding graph")
        mantissa, exponent = self.decode(self.ratio(1, count))
        product = index * mantissa, exponent
        return self.unit if compare(product, (1, 0)) > 0 else self.rounded(product)


def dyadic_source(native, word):
    mantissa, exponent = native.decode(word)
    if exponent >= 0:
        return mantissa << exponent, 1
    return mantissa, 1 << -exponent


def rational_in_preimage(index, count, precision, source_precision, lower_power):
    require(precision >= source_precision > lower_power, "Shortcut excludes r=h")
    denominator = 1 << (source_precision + 1)
    centre = denominator - (1 << (source_precision + 1 - lower_power))
    low = centre - 1
    high = centre + (3 if precision == source_precision else 1)
    scaled = index * denominator
    return count * low <= scaled and (scaled < count * high if precision == source_precision
                                      else scaled <= count * high)
