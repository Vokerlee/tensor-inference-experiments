"""Exact small-domain tools for finite-randomness activation certificates.

Moment identities and polynomial independence constructions are classical.
Arithmetic is rational/unbounded; this module is not a hardware implementation.
"""

from fractions import Fraction
from itertools import product
from math import isqrt


def gf8_multiply(left: int, right: int) -> int:
    """Multiply modulo t^3+t+1, represented by binary polynomial 0b1011."""
    if not 0 <= left < 8 or not 0 <= right < 8:
        raise ValueError('GF8 operands must be three-bit field elements')
    result = 0
    while right:
        if right & 1:
            result ^= left
        right >>= 1
        left <<= 1
        if left & 8:
            left ^= 0b1011
    return result


def fourwise_gf8(indices):
    """Enumerate all degree-three coefficient seeds, including zero."""
    if len(set(indices)) != len(indices) or any(not 0 <= i < 8 for i in indices):
        raise ValueError('Field evaluation indices must be distinct GF8 elements')
    result = []
    for coefficients in product(range(8), repeat=4):
        row = []
        for index in indices:
            value = 0
            for coefficient in reversed(coefficients):
                value = gf8_multiply(value, index) ^ coefficient
            row.append(value)
        result.append(row)
    return result


def quantizer_parameters(inputs, steps, probability_denominator):
    if len(inputs) != len(steps) or any(step <= 0 for step in steps):
        raise ValueError('Supply one positive step per input')
    if probability_denominator <= 0:
        raise ValueError('The finite probability denominator must be positive')
    lower = [value // step for value, step in zip(inputs, steps)]
    counts = [probability_denominator * (value - code * step) // step
              for value, code, step in zip(inputs, lower, steps)]
    probabilities = [Fraction(count, probability_denominator) for count in counts]
    bias = [code * step + step * p - value
            for value, code, step, p in zip(inputs, lower, steps, probabilities)]
    variance = [step ** 2 * p * (1 - p) for step, p in zip(steps, probabilities)]
    fourth = [step ** 4 * p * (1 - p) * (1 - 3 * p + 3 * p * p)
              for step, p in zip(steps, probabilities)]
    return lower, counts, bias, variance, fourth


def moment_envelope(weight, steps, probability_denominator, bias, variance, fourth,
                    group_size=3):
    """Compute exact moments and the prepared-group upper envelope."""
    dimension = len(steps)
    if any(len(row) != dimension for row in weight):
        raise ValueError('Weight and input dimensions disagree')
    columns = list(zip(*weight))
    diagonal = [sum(value * value for value in column) for column in columns]
    gram = [[sum(a * b for a, b in zip(left, right)) for right in weight]
            for left in weight]
    gamma = max(sum(map(abs, row)) for row in gram)
    mean = sum(d * v for d, v in zip(diagonal, variance))
    second_variance = sum(d * d * (m4 - v * v)
                          for d, m4, v in zip(diagonal, fourth, variance))
    for left in range(dimension):
        for right in range(left + 1, dimension):
            cross = sum(a * b for a, b in zip(columns[left], columns[right]))
            second_variance += 4 * cross * cross * variance[left] * variance[right]
    mean_upper = fourth_upper = Fraction(0)
    metadata = []
    for start in range(0, dimension, group_size):
        stop = min(start + group_size, dimension)
        if len(set(steps[start:stop])) != 1:
            raise ValueError('A group must have a common quantization step')
        maximum = max(diagonal[start:stop])
        group_variance = sum(variance[start:stop])
        mean_upper += maximum * group_variance
        fourth_upper += maximum * maximum * steps[start] ** 2 * group_variance
        metadata.append(maximum)
    variance_upper = 2 * gamma * max(variance) * mean_upper + fourth_upper
    bias_squared_upper = gamma * sum(value * value for value in bias)
    bias_cap_squared = gamma * sum(Fraction(step * step, probability_denominator ** 2)
                                   for step in steps)
    output_bias_squared = sum(sum(a * b for a, b in zip(row, bias)) ** 2 for row in weight)
    assert 0 <= mean <= mean_upper and 0 <= second_variance <= variance_upper
    assert output_bias_squared <= bias_squared_upper <= bias_cap_squared
    return dict(centered_mean=mean, centered_variance=second_variance,
                mean_upper=mean_upper, variance_upper=variance_upper,
                measured_bias_squared_upper=bias_squared_upper,
                bias_cap_squared=bias_cap_squared, output_bias_squared=output_bias_squared,
                operator_squared_upper=gamma, group_metadata=metadata)


def sqrt_upper(value, fractional_bits=32):
    """Enclose a nonnegative rational square root from above using integers."""
    value = Fraction(value)
    if value < 0:
        raise ValueError('A nonnegative radicand is required')
    denominator = 1 << fractional_bits
    scaled = (value.numerator * denominator ** 2 + value.denominator - 1) // value.denominator
    root = isqrt(scaled)
    root += root * root < scaled
    result = Fraction(root, denominator)
    assert result * result >= value
    return result


def risk_radius(envelope, alpha, *, measured_bias=False):
    if not 0 < alpha < 1:
        raise ValueError('Risk must be strictly between zero and one')
    bias_key = 'measured_bias_squared_upper' if measured_bias else 'bias_cap_squared'
    tail = sqrt_upper(envelope['variance_upper'] * (1 - alpha) / alpha)
    return sqrt_upper(envelope[bias_key]) + sqrt_upper(envelope['mean_upper'] + tail)


def rational_json(value):
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: rational_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [rational_json(item) for item in value]
    return value
