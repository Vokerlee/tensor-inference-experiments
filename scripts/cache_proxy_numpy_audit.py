"""Independent NumPy rounding/decision and local-output oracle for cache probes."""

import numpy as np


def choices(values, widths, norm):
    values = np.asarray(values, dtype=np.float64)
    maximum = np.max(np.abs(values), axis=-1, keepdims=True)
    active = maximum[:, 0] > 0

    def quantize(bits):
        ideal = np.where(maximum > 0, maximum / ((1 << (bits - 1)) - 1), 1.)
        exponent = np.ceil(np.log2(ideal)).astype(np.int32)
        codes = np.rint(np.ldexp(values, -exponent))
        return codes, exponent

    original, exponent8 = quantize(8)
    radius = np.sqrt(values.shape[1]) / 2 if norm == 'l2' else .5
    measure = (lambda x: np.linalg.norm(x, axis=-1)) if norm == 'l2' else (lambda x: np.max(np.abs(x), axis=-1))
    lower = np.maximum(0, measure(original) - radius)
    result = {}
    for bits in widths:
        codes, exponent = quantize(bits)
        residual = original - np.ldexp(codes, exponent - exponent8)
        with np.errstate(divide='ignore', invalid='ignore'):
            bound = (measure(residual) + radius) / lower
        bound = np.where(active, bound, 0.)
        legal = ((exponent[:, 0] + bits - 2 <= 127) & (exponent[:, 0] + bits - 2 >= -133)) | ~active
        result[bits] = np.ldexp(codes, exponent), np.where(legal, bound, np.inf)
    return result


def select(values, candidates, policy, tolerance):
    values = np.asarray(values, dtype=np.float64)
    if policy.startswith('uniform'):
        bits = int(policy.removeprefix('uniform'))
        if bits == 9:
            return np.full(len(values), 9, np.int32), values.copy(), np.zeros(len(values))
        approximation, bound = candidates[bits]
        legal = np.isfinite(bound)
        return np.where(legal, bits, 9), np.where(legal[:, None], approximation, values), bound
    widths = np.full(len(values), 9, np.int32)
    approximation, bound = values.copy(), np.zeros(len(values))
    for bits, (candidate, error) in sorted(candidates.items()):
        take = (widths == 9) & (error <= tolerance)
        widths[take], approximation[take], bound[take] = bits, candidate[take], error[take]
    return widths, approximation, bound


def unique_history(call, data):
    source, positions = data['source'][0], data['positions']
    channels = call['input_shape'][1]
    _, _, _, height, width = call['padded_shape']
    spatial = source.reshape(4, len(positions), channels, 3, 3).transpose(0, 1, 3, 4, 2)
    front = max(0, 2 - (call['cache_shape'][2] if call['cache_shape'] else 0))
    pixels = {}
    for frame in range(front, 2):
        for row, position in enumerate(positions):
            example, position = divmod(int(position), (height - 2) * (width - 2))
            top, left = divmod(position, width - 2)
            for ky in range(3):
                for kx in range(3):
                    y, x = top + ky, left + kx
                    if not (1 <= y < height - 1 and 1 <= x < width - 1):
                        continue
                    key = example, frame, y, x
                    current = spatial[frame, row, ky, kx]
                    if key in pixels and pixels[key].tobytes() != current.tobytes():
                        raise ValueError('inconsistent overlapping history samples')
                    pixels[key] = current
    return np.stack(list(pixels.values()))


def local_outputs(source, weight):
    planes = weight.transpose(2, 1, 3, 4, 0).reshape(3, -1, weight.shape[0])
    return np.stack([sum(source[index + tap] @ planes[tap] for tap in range(3)) for index in range(2)])


def audit_call(call, sample, weight, rows, arrays, widths):
    channels = call['input_shape'][1]
    group = rows[0]['group']
    source = sample['source'][0].astype(np.float64)
    unique = unique_history(call, sample).reshape(-1, group).astype(np.float64)
    cells = source[:2].reshape(2, source.shape[1], channels, 3, 3).transpose(0, 1, 3, 4, 2).reshape(-1, group)
    probes = {norm: (choices(cells, widths, norm), choices(unique, widths, norm)) for norm in ('l2', 'linf')}
    reference = local_outputs(source, weight)
    np.testing.assert_allclose(arrays['reference_output'], reference, rtol=1e-11, atol=1e-11)
    for row in rows:
        policy, tolerance = row['policy'], row['tolerance']
        norm = policy if policy in probes else 'l2'
        bits, _, bound = select(unique, probes[norm][1], policy, tolerance)
        _, approximation, _ = select(cells, probes[norm][0], policy, tolerance)
        changed = source.copy()
        changed[:2] = approximation.reshape(2, source.shape[1], 3, 3, channels).transpose(0, 1, 4, 2, 3).reshape(2, source.shape[1], -1)
        error = local_outputs(changed, weight) - reference
        tag = policy if tolerance is None else f'{policy}-{tolerance:g}'
        if not np.array_equal(arrays[tag + '-widths'], bits):
            raise ValueError('independent source-cell precision decision differs')
        np.testing.assert_allclose(arrays[tag + '-input-bound'], bound, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(arrays[tag + '-output-error'], error, rtol=1e-9, atol=1e-10)
        counts = {str(width): int(np.count_nonzero(bits == width)) for width in (*widths, 9)}
        headers = 3 * ((len(unique) + 1) // 2)
        code = sum(int(key) * group * count // 8 for key, count in counts.items())
        descriptors = 9 * len(unique) + 8 if policy in probes else 0
        expected = {'cell_width_counts': counts, 'sampled_history_pixels': len(unique) * group // channels,
                    'sampled_source_values': unique.size, 'controller_cells': len(unique),
                    'estimated_code_bytes': code, 'estimated_header_bytes': headers,
                    'estimated_descriptor_bytes': descriptors, 'estimated_payload_bytes': code + headers + descriptors}
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError('independent sampled rate or precision counts differ')
        numerical = {'reference_output_l2': np.linalg.norm(reference), 'output_error_l2': np.linalg.norm(error),
                     'output_relative_l2': np.linalg.norm(error) / np.linalg.norm(reference),
                     'output_maximum_error': np.max(np.abs(error)),
                     'mean_code_bits': sum(int(key) * count for key, count in counts.items()) / len(unique)}
        for key, value in numerical.items():
            np.testing.assert_allclose(row[key], value, rtol=1e-9, atol=1e-10)
    return {'call': rows[0]['call'], 'layer': call['layer'], 'policies': len(rows),
            'source_cells': len(unique), 'output_scalars_per_policy': reference.size}
