"""Exact-real diagnostic witnesses for a declared dyadic quantizer class."""

from fractions import Fraction as F


def power(exponent):
    return F(2) ** exponent


def ceiling(number):
    if number <= 0:
        raise ValueError("a positive covering ratio is required")
    exponent = number.numerator.bit_length() - number.denominator.bit_length()
    return exponent + int(power(exponent) < number)


def quantize(values, positive, negative=None):
    negative = positive if negative is None else negative
    if any(type(q) is not int or q < 1 for q in (positive, negative)):
        raise ValueError("positive integer code bounds are required")
    values = tuple(F(x) for x in values)
    ratio = max((max(F(0), x / positive, -x / negative) for x in values), default=F(0))
    exponent = ceiling(ratio) if ratio else None
    step = power(exponent) if exponent is not None else F(1)
    codes = tuple(round(x / step) for x in values)
    if not all(-negative <= k <= positive for k in codes):
        raise ValueError("range-covering quantizer emitted an invalid code")
    error = max((abs(x - k * step) for x, k in zip(values, codes, strict=True)), default=F(0))
    return dict(exponent=exponent, codes=codes, error=error)


def magnitude_interval(interval):
    low, high = map(F, interval)
    if low > high:
        raise ValueError("reversed source interval")
    return (F(0) if low <= 0 <= high else min(abs(low), abs(high))), max(abs(low), abs(high))


def failing_bands(low, high, exponent, tolerance):
    step = power(exponent)
    bands = []
    if step <= 2 * tolerance:
        return bands
    for k in range(low // step, high // step + 1):
        left, right = k * step + tolerance, (k + 1) * step - tolerance
        first, last = max(low, left), min(high, right)
        first_open, last_open = first == left, last == right
        if first < last or (first == last and not first_open and not last_open):
            bands.append(dict(index=k, low=first, high=last, low_open=first_open, high_open=last_open))
    return bands


def representative(interval, tolerance, formats=(1, 7, 127)):
    if type(tolerance) not in (int, F) or tolerance <= 0:
        raise ValueError("a positive exact common tolerance is required")
    if not formats or any(type(q) is not int or q <= 0 or q % 2 == 0 for q in formats):
        raise ValueError("declare a nonempty odd integer format family")
    tolerance = F(tolerance)
    original = tuple(map(F, interval))
    low, high = magnitude_interval(original)
    levels, obligations = [], []
    if high <= tolerance:
        first, selected, band = None, high, None
    else:
        first = ceiling(2 * tolerance)
        if power(first) <= 2 * tolerance:
            first += 1
        while True:
            bands = failing_bands(low, high, first, tolerance)
            levels.append(dict(exponent=first, bands=bands))
            if bands:
                break
            first += 1
        band = bands[-1]
        limit = band["high"]
        required = band["low"]
        for q in formats:
            exponent = first
            while q * power(exponent - 1) < high:
                threshold = q * power(exponent - 1)
                anchor = limit > threshold
                bound = threshold if anchor else q * power(first - 1)
                required = max(required, bound)
                obligations.append(dict(q=q, exponent=exponent, threshold=threshold,
                                        route="anchor" if anchor else "self-failure", required=bound))
                exponent += 1
        if band["low"] == band["high"]:
            selected = limit
        else:
            if required >= limit:
                raise ValueError("rightmost failing band cannot satisfy a threshold obligation")
            selected = (required + limit) / 2
        if any(selected <= o["required"] for o in obligations):
            raise ValueError("a strict representative obligation was not met")
    signed = selected if original[0] <= selected <= original[1] else -selected
    if not original[0] <= signed <= original[1]:
        raise ValueError("representative has no signed source preimage")
    return dict(interval=original, magnitude=(low, high), first_failure=first, levels=levels,
                rightmost_band=band, obligations=obligations, selected_magnitude=selected, selected=signed)
