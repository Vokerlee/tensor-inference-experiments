"""Independent NumPy arithmetic for auditing sampled transform corrections.

No selection or quantization implementation from the numerical oracle is
imported. Integer witnesses validate outputs; mask reconstruction additionally
checks the strong factor/five/direct baseline and the stated capacity guard.
"""

import numpy as np


def bf16_round(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('finite checkpoint values required')
    words = values.view(np.uint32)
    return ((words + np.uint32(0x7fff) + ((words >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def quantize(values, bits, *, weights=False):
    """POT containing scales, independently derived with FP64 logarithms."""
    values = np.asarray(values, dtype=np.float32)
    limit = (1 << (bits - 1)) - 1
    padding = (-values.shape[1 if weights else -1]) % 256
    widths = ((0, 0), (0, padding), (0, 0)) if weights else ((0, 0), (0, 0), (0, padding))
    padded = np.pad(values, widths)
    grouped = padded.reshape(3, -1, 256, padded.shape[-1]) if weights else padded.reshape(4, padded.shape[1], -1, 256)
    maximum = np.abs(grouped).max(axis=(0, 2) if weights else -1).astype(np.float64)
    exponent = np.ceil(np.log2(np.where(maximum > 0, maximum / limit, 1))).astype(np.int32)
    scale = np.ldexp(np.ones_like(exponent, dtype=np.float32), exponent)
    expanded = scale[None, :, None] if weights else scale[..., None]
    codes = np.clip(np.rint(grouped / expanded), -limit, limit).astype(np.int8)
    return codes.reshape(padded.shape), exponent


def encoded_weights(weight, order):
    axes = (2, 1, 3, 4, 0) if order == 'channel-major' else (2, 3, 4, 1, 0)
    rounded = bf16_round(weight)
    return quantize(rounded.transpose(axes).reshape(3, -1, weight.shape[0]), 7, weights=True)


def encoded_source(values, channels, order):
    if order == 'tap-major':
        values = values.reshape(4, values.shape[1], channels, 3, 3).transpose(0, 1, 3, 4, 2).reshape(4, values.shape[1], -1)
    return quantize(values, 8)


def _pair(first, second):
    return np.any(first != 0, axis=-1).astype(np.int32) + (
        np.any(second != 0, axis=-1) & np.any(first != second, axis=-1)).astype(np.int32)


def masks(codes, exponents, weight_codes, cap):
    if cap not in (1, 2, 4, 8):
        raise ValueError('audited cap must be 1, 2, 4 or 8')
    grouped = codes.astype(np.int64).reshape(4, codes.shape[1], -1, 256)
    active = np.any(grouped != 0, axis=-1)
    anchor = np.where(active, exponents, 1000).min(axis=0)
    anchor = np.where(active.any(axis=0), anchor, 0)
    shifts = np.where(active, exponents - anchor[None], 0)
    aligned = np.left_shift(grouped, np.clip(shifts, 0, 31)[..., None])
    a, b, c, d = aligned
    transform = np.stack((a - c, b + c, c - b, b - d))
    sparse_work = np.any(transform != 0, axis=-1).sum(axis=0)
    exceptions = (np.abs(transform) > 127).sum(axis=(0, 3))
    wide = np.abs(transform).max(axis=-1) > 127
    normalized = np.right_shift(transform, wide[..., None])
    factor_allowed = ((shifts <= 31).all(axis=0) & (np.abs(aligned).max(axis=(0, 3)) <= 127)
                      & (~wide | ((transform & 1) == 0).all(axis=-1)).all(axis=0)
                      & (np.abs(normalized).max(axis=(0, 3)) <= 127))
    factor_work = np.any(normalized != 0, axis=-1).sum(axis=0)

    a, b, c, d = grouped
    ea, eb, ec, _ = exponents
    eab, ecb = np.minimum(ea, eb), np.minimum(ec, eb)
    diff0 = (a << np.clip(ea - eab, 0, 1)[..., None]) - (b << np.clip(eb - eab, 0, 1)[..., None])
    diff1 = (c << np.clip(ec - ecb, 0, 1)[..., None]) - (b << np.clip(eb - ecb, 0, 1)[..., None])
    direct = _pair(a, b) + _pair(b, c) + _pair(c, d)
    five = (np.any(diff0 != 0, axis=-1).astype(np.int32) + np.any(diff1 != 0, axis=-1)
            + active[1] + _pair(c, d))
    five_allowed = ((np.abs(ea - eb) <= 1) & (np.abs(ec - eb) <= 1) & active[:3].all(axis=0)
                    & (np.abs(diff0).max(axis=-1) <= 127) & (np.abs(diff1).max(axis=-1) <= 127)
                    & (five < direct))
    weight = weight_codes.astype(np.int32)
    u, v, w = weight
    full = np.stack((u, u + v + w, u - v + w, w)).reshape(4, -1, 256, weight.shape[-1])
    full_legal = np.abs(full).max(axis=(0, 2, 3)) <= 127
    five_legal = np.abs(u + v).reshape(-1, 256, weight.shape[-1]).max(axis=(1, 2)) <= 127
    fallback = np.where(five_allowed & five_legal[None], five, direct)
    baseline = np.where(factor_allowed & full_legal[None], np.minimum(factor_work, fallback), fallback)
    candidate = ((shifts <= 1).all(axis=0) & full_legal[None] & (exceptions > 0)
                 & (exceptions <= cap) & (sparse_work < baseline))
    selected = candidate & ((baseline - sparse_work) * 256 > exceptions * 132)
    return {'selected': selected, 'candidate': candidate, 'baseline': baseline,
            'exceptions': exceptions, 'sparse-work': sparse_work}


def statistics(payload):
    selected, baseline = payload['selected'], payload['baseline']
    actual = np.where(selected, payload['sparse-work'][..., None], baseline)
    count = int(np.where(selected, payload['exceptions'][..., None], 0).sum())
    saved = int((baseline - actual).sum())
    return {'sampled_row_k_n_groups': selected.size, 'selected_rows': int(selected.sum()),
            'candidate_rows': int(payload['candidate'].sum()), 'baseline_vectors': int(baseline.sum()),
            'selected_vectors': int(actual.sum()), 'saved_vectors': saved,
            'corrected_coordinates': count, 'saved_lhs_capacity_bytes': saved * 256,
            'weight_row_capacity_bytes': count * 128, 'exception_record_bytes': count * 4,
            'net_row_capacity_bytes_before_cold_weights': saved * 256 - count * 132,
            'selected_k_n_groups': int(selected.any(axis=0).sum())}


def check_mask(stored, expected):
    if stored.shape != expected.shape or not np.array_equal(stored, expected):
        raise ValueError('reconstructed correction mask differs')


def witness_expected(codes, exponents, weights, weight_exponents):
    """Independent INT64 direct convolution followed by one binary scaling."""
    active = np.any(codes != 0, axis=-1)
    anchor = int(np.where(active, exponents[..., 0], 1000).min()) if active.any() else 0
    shifts = np.where(active, exponents[..., 0] - anchor, 0)
    if np.any((shifts < 0) | (shifts > 1)):
        raise ValueError('correction witness outside bounded source contract')
    aligned = codes.astype(np.int64) << shifts[..., None]
    integer = np.stack([sum(aligned[o + tap] @ weights[tap].astype(np.int64) for tap in range(3))
                        for o in range(2)], axis=1)
    return np.ldexp(integer.astype(np.float32), anchor + weight_exponents[0])


def check_witness(payload):
    expected = witness_expected(payload['source_codes'], payload['source_exponents'],
                                payload['weight_codes'], payload['weight_exponents'])
    for key in ('actual', 'direct', 'integer_reference'):
        value = payload[key]
        if value.shape != expected.shape or value.dtype != expected.dtype or value.tobytes() != expected.tobytes():
            raise ValueError(f'independent INT64 witness output differs: {key}')
    return expected
