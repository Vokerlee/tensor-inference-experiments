"""Independent source-word moments for complete W8 controls, without Torch."""

import math

import numpy as np

from bf16_probability_counts import probability_counts


def bf16_source(values):
    bits = values.astype("<f4").view("<u4")
    high, low = bits >> 16, bits & 65535
    increment = (low > 32768) | ((low == 32768) & ((high & 1) != 0))
    words = (high + increment).astype("<u2")
    result = (words.astype("<u4") * np.uint32(65536)).view("<f4").astype(np.float64)
    assert np.isfinite(result).all()
    return result, words


def moment_arrays(source, words, weight):
    rows, reduction = source.shape
    groups = (reduction + 255) // 256
    names = ("group_variance", "group_maximum", "measured_bias", "bias_cap",
             "exact_mean", "group_mean", "fourth_upper", "exponents")
    arrays = {name: np.zeros((3, rows, groups), dtype=np.int32 if name == "exponents" else np.float64)
              for name in names}
    biases, rne = [], []
    diagonal = np.sum(weight**2, axis=0)
    probability_hashes = []
    from hashlib import sha256
    for b, bits in enumerate((4, 6, 8)):
        bias = np.zeros_like(source)
        candidate = np.zeros_like(source)
        probabilities = []
        for g, first in enumerate(range(0, reduction, 256)):
            block = source[:, first:first + 256]
            limit = (1 << (bits - 1)) - 1
            maximum = np.max(np.abs(block), axis=1)
            exponent = np.array([int(math.ceil(math.log2(v / limit))) if v else 0 for v in maximum], dtype=np.int32)
            scale = np.exp2(exponent)[:, None]
            low, count = probability_counts(words[:, first:first+256], exponent[:, None])
            probabilities.append(count)
            probability = count.astype(np.float64) / 256
            variance = scale**2 * probability * (1 - probability)
            bias[:, first:first+256] = scale * (low + probability) - block
            candidate[:, first:first+256] = np.round(block / scale) * scale
            coefficient = float(np.max(diagonal[first:first+256]))
            arrays["exponents"][b, :, g] = exponent
            arrays["group_variance"][b, :, g] = np.sum(variance, axis=1)
            arrays["group_maximum"][b, :, g] = np.max(variance, axis=1)
            arrays["measured_bias"][b, :, g] = np.sum(bias[:, first:first+256]**2, axis=1)
            arrays["bias_cap"][b, :, g] = len(block[0]) * (scale[:, 0] / 256)**2
            arrays["exact_mean"][b, :, g] = np.sum(variance * diagonal[first:first+256], axis=1)
            arrays["group_mean"][b, :, g] = coefficient * np.sum(variance, axis=1)
            arrays["fourth_upper"][b, :, g] = coefficient**2 * scale[:, 0]**2 * np.sum(variance, axis=1)
        probabilities = np.concatenate(probabilities, axis=1)
        probability_hashes.append(sha256(probabilities.astype("<i2").tobytes()).hexdigest())
        biases.append(np.sum((bias @ weight.T)**2, axis=1))
        rne.append(np.sum(((candidate - source) @ weight.T)**2, axis=1))
    arrays.update(bias_output_squared=np.stack(biases), rne_error_squared=np.stack(rne),
                  reference_squared=np.sum((source @ weight.T)**2, axis=1))
    return arrays, probability_hashes
