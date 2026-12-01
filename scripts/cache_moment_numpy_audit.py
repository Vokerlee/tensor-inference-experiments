"""Independent NumPy checks for shared cache moments; no runtime GEMM policy."""

import numpy as np


def quantize(values, bits):
    maximum = np.max(np.abs(values), axis=-1)
    _, power = np.frexp(maximum)
    exponent = power.astype(np.int32) - (bits - 1)
    limit = (1 << (bits - 1)) - 1
    exponent += maximum > np.ldexp(np.full_like(maximum, limit), exponent)
    exponent = np.where(maximum > 0, exponent, 0).astype(np.int32)
    codes = np.rint(np.ldexp(values, -exponent[..., None]))
    return codes, exponent


def receiving_kernel(weight):
    outputs, channels = weight.shape[:2]
    planes = weight.transpose(2, 3, 4, 1, 0).reshape(3, 9 * channels, outputs)
    padded = np.pad(planes, ((0, 0), (0, (-9 * channels) % 256), (0, 0)))
    grouped = padded.reshape(3, -1, 256, outputs)
    maximum = np.max(np.abs(grouped), axis=(0, 2))
    _, power = np.frexp(maximum)
    exponent = power.astype(np.int32) - 6
    exponent += maximum > np.ldexp(np.full_like(maximum, 63), exponent)
    exponent = np.where(maximum > 0, exponent, 0).astype(np.int32)
    codes = np.rint(np.ldexp(grouped, -exponent[None, :, None]))
    actual = np.ldexp(codes, exponent[None, :, None]).reshape(3, -1, outputs)[:, :9 * channels]
    return actual.reshape(3, 3, 3, channels, outputs).transpose(4, 3, 0, 1, 2)


def history_cells(source, group):
    channels = source.shape[-1] // 9
    return source[:2].reshape(2, source.shape[1], channels, 3, 3).transpose(0, 1, 3, 4, 2).reshape(-1, channels // group, group)


def output_error(source, approximation, kernel):
    channels = kernel.shape[1]
    restored = approximation.reshape(2, source.shape[1], 3, 3, channels).transpose(0, 1, 4, 2, 3).reshape(source[:2].shape)
    difference = restored - source[:2]
    planes = kernel.transpose(2, 1, 3, 4, 0).reshape(3, -1, kernel.shape[0])
    return np.stack((difference[0] @ planes[0] + difference[1] @ planes[1], difference[1] @ planes[0]))


def audit_call(call, sample, weight, rows, arrays, uniform_rows=()):
    source = sample['source'][0].astype(np.float64)
    group = rows[0]['group']
    original = history_cells(source, group)
    codes, exponents = quantize(original, 4)
    np.testing.assert_array_equal(arrays['source4_codes'].reshape(original.shape), codes)
    np.testing.assert_array_equal(arrays['source4_exponents'], exponents)
    base = np.ldexp(codes, exponents[..., None])
    residual = np.ldexp(original - base, -exponents[..., None])
    if np.max(np.abs(residual)) > .5:
        raise ValueError('residual outside containing nearest-rounding grid')
    kernel = receiving_kernel(weight)
    pixel_weights = kernel[:, :, :2].transpose(1, 2, 3, 4, 0).reshape(weight.shape[1] // group, group, -1)
    gram = pixel_weights @ pixel_weights.transpose(0, 2, 1)
    normalizer = np.max(np.diagonal(gram, axis1=1, axis2=2), axis=-1)
    gram /= normalizer[:, None, None]
    eigenvalues = np.maximum(0, np.linalg.eigvalsh(gram))
    np.testing.assert_allclose(arrays['weight_eigenvalues'], eigenvalues, rtol=2e-10, atol=1e-10)
    basis = arrays['principal_basis']
    np.testing.assert_allclose(basis.transpose(0, 2, 1) @ basis, np.broadcast_to(np.eye(4), (len(basis), 4, 4)), atol=1e-12)
    rayleigh = basis.transpose(0, 2, 1) @ gram @ basis
    np.testing.assert_allclose(np.linalg.eigvalsh(rayleigh), eigenvalues[:, -4:], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(gram @ basis, basis @ rayleigh, rtol=1e-4, atol=2e-6)
    baseline = output_error(source, base, kernel)
    np.testing.assert_allclose(arrays['baseline_output_error'], baseline, rtol=1e-9, atol=1e-10)
    base_energy = np.sum(baseline ** 2)
    source_energy = np.sum((base - original) ** 2)
    for row in uniform_rows:
        uniform_codes, uniform_exponents = quantize(original, row['bits'])
        error = output_error(source, np.ldexp(uniform_codes, uniform_exponents[..., None]), kernel)
        np.testing.assert_allclose(arrays[f'uniform{row["bits"]}-output-error'], error, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(row['output_error_l2'], np.linalg.norm(error), rtol=1e-9, atol=1e-10)
        if row['code_header_bits_per_value'] != row['bits'] + 12/group:
            raise ValueError('uniform rate differs')
    for row in rows:
        label, rank = row['basis'], row['rank']
        if label == 'ones':
            directions = np.ones((*basis.shape[:2], 1)) / np.sqrt(group)
        elif label == 'weight-sign':
            directions = np.where(basis[:, :, :1] >= 0, 1., -1.) / np.sqrt(group)
        else:
            directions = basis[:, :, :rank]
        bound = np.sum(np.abs(directions), axis=1) / 2
        moment_exponents = np.where(bound > 0, np.ceil(np.log2(bound / 127)), 0).astype(np.int32)
        moments = np.sum(residual[..., None] * directions[None], axis=2)
        moment_codes = np.rint(np.ldexp(moments, -moment_exponents[None]))
        np.testing.assert_array_equal(arrays[label+'-moment-exponents'], moment_exponents)
        np.testing.assert_array_equal(arrays[label+'-moment-codes'], moment_codes)
        restored_moments = np.ldexp(moment_codes, moment_exponents[None])
        correction = np.sum(restored_moments[:, :, None] * directions[None], axis=-1)
        reconstructed = base + np.ldexp(correction, exponents[..., None])
        error = output_error(source, reconstructed, kernel)
        np.testing.assert_allclose(arrays[label+'-output-error'], error, rtol=1e-8, atol=1e-10)
        expected = {'baseline_output_error_l2': np.sqrt(base_energy),
                    'corrected_output_error_l2': np.linalg.norm(error),
                    'receiving_error_energy_ratio': np.sum(error**2)/base_energy,
                    'source_error_energy_ratio': np.sum((reconstructed-original)**2)/source_energy,
                    'mean_top1_weight_energy': np.mean(eigenvalues[:, -1]/eigenvalues.sum(-1)),
                    'mean_top4_weight_energy': np.mean(eigenvalues[:, -4:].sum(-1)/eigenvalues.sum(-1)),
                    'proposed_code_moment_header_bits_per_value': 4+8*rank/group+12/group,
                    'basis_fp32_capacity_bytes': directions.size*4,
                    'output_coefficients_fp32_capacity_bytes': len(basis)*2*9*weight.shape[0]*rank*4,
                    'projection_scalar_multiplies_per_cell': group*rank,
                    'correction_vector_fmas_per_pair_per_spatial_row': 27*len(basis)*weight.shape[0]*rank}
        for key, value in expected.items():
            np.testing.assert_allclose(row[key], value, rtol=1e-8, atol=1e-10, err_msg=key)
    return {'layer': call['layer'], 'variants': len(rows), 'uniform_baselines': len(uniform_rows),
            'source_cells': int(np.prod(original.shape[:2])), 'source_values': original.size,
            'output_scalars_per_variant': baseline.size}
