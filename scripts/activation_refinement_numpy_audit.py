"""Independent NumPy reconstruction of posterior-precision sample evidence.

Only immutable BF16-derived weights and native captured values enter this
reference. It imports no policy implementation and does not execute Torch.
"""

import hashlib
from math import ceil

import numpy as np


def same(actual, expected):
    if np.asarray(actual).shape != np.asarray(expected).shape:
        raise ValueError("evidence geometry changed")
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-14)


def quantize(values, bits, maximum_axes):
    maximum = np.max(np.abs(values), axis=maximum_axes)
    exponent = np.zeros(maximum.shape, dtype=np.int32)
    active = maximum > 0
    exponent[active] = np.ceil(
        np.log2(maximum[active] / ((1 << (bits - 1)) - 1))
    ).astype(np.int32)
    return exponent


def prepare(weight):
    """Independent shared-tap W7 codes/scales and each N128 window norm."""
    if weight.ndim != 5 or weight.shape[-3:] != (3, 3, 3):
        raise ValueError("three3x3 temporal kernel required")
    outputs, channels = weight.shape[:2]
    original_k = channels * 9
    temporal = (
        weight.transpose(2, 3, 4, 1, 0)
        .reshape(3, original_k, outputs)
        .astype(np.float64)
    )
    temporal = np.pad(temporal, ((0, 0), (0, (-original_k) % 256), (0, 0)))
    grouped = temporal.reshape(3, -1, 256, outputs)
    exponent = quantize(grouped, 7, (0, 2))
    codes = np.clip(
        np.rint(np.ldexp(grouped, -exponent[None, :, None, :])), -63, 63
    ).astype(np.int8)
    restored = np.ldexp(codes.astype(np.float64), exponent[None, :, None, :]).reshape(
        -1, outputs
    )
    windows = []
    for first in range(0, outputs, 128):
        value = np.ascontiguousarray(restored[:, first : first + 128])
        gram = value.T @ value
        norms = {
            "frobenius": float(np.linalg.norm(value)),
            "induced": float(
                np.sqrt(
                    np.max(np.sum(abs(value), axis=0))
                    * np.max(np.sum(abs(value), axis=1))
                )
            ),
            "gram_gershgorin": float(np.sqrt(np.max(np.sum(abs(gram), axis=1)))),
            "spectral_oracle": float(np.sqrt(max(0.0, np.linalg.eigvalsh(gram)[-1]))),
        }
        windows.append((value, norms))
    return original_k, windows


def temporal_rows(values):
    return (
        np.stack((values[:3], values[1:]))
        .transpose(0, 2, 1, 3)
        .reshape(-1, values.shape[0] * values.shape[-1] * 3 // 4)
    )


def audit_pair(source, saved, prepared, norm_records, settings, declared):
    """Rebuild all row errors, norm bounds, decisions and physical vector counts."""
    original_k, windows = prepared
    high = np.pad(source.astype(np.float64), ((0, 0), (0, 0), (0, (-original_k) % 256)))
    groups = high.reshape(4, source.shape[1], -1, 256)
    exponents = quantize(groups, 8, (-1,))
    codes = np.clip(np.rint(np.ldexp(groups, -exponents[..., None])), -127, 127).astype(
        np.int8
    )
    if not np.array_equal(codes.reshape(high.shape), saved["source_codes"]):
        raise ValueError("current input codes changed")
    if not np.array_equal(exponents, saved["source_exponents"]):
        raise ValueError("current input scales changed")
    approximation = np.ldexp(codes.astype(np.float64), exponents[..., None]).reshape(
        high.shape
    )
    error_sq = np.sum((high - approximation) ** 2, axis=-1)
    error_norm = np.sqrt(np.stack((error_sq[:3].sum(0), error_sq[1:].sum(0)))).flatten()
    same(saved["input_error_norms"], error_norm)
    a, b = temporal_rows(high), temporal_rows(approximation)
    verified = 0
    for window, (weight, norms) in enumerate(windows):
        record = norm_records[window]
        if (
            hashlib.sha256(weight.tobytes()).hexdigest()
            != record["weight_dequant_sha256"]
        ):
            raise ValueError("independent prepared coefficients differ")
        if list(weight.shape) != record["weight_shape"]:
            raise ValueError("prepared coefficient shape changed")
        hi, lo = a @ weight, b @ weight
        same(saved[f"window{window}_high"], hi)
        same(saved[f"window{window}_low"], lo)
        norm = np.linalg.norm(hi, axis=1)
        true_error = np.linalg.norm(hi - lo, axis=1)
        relative = np.full(norm.shape, np.inf)
        np.divide(true_error, norm, out=relative, where=norm > 0)
        relative[(norm == 0) & (true_error == 0)] = 0
        same(saved[f"window{window}_true_relative"], relative)
        low_norm = np.linalg.norm(lo, axis=1)
        for mode, declared_norm in record["norms"].items():
            same(declared_norm, norms[mode])
            delta = error_norm * norms[mode]
            bound = np.full(delta.shape, np.inf)
            denominator = low_norm - delta
            np.divide(delta, denominator, out=bound, where=denominator > 0)
            bound[delta == 0] = 0
            same(saved[f"window{window}_{mode}_bound"], bound)
            if np.any(true_error > delta + 1e-11 * np.maximum(norm, 1e-300)):
                raise ValueError("independent real-product error exceeds bound")
            masks = []
            for tolerance in settings["tolerances"]:
                take = bound <= tolerance
                masks.append(take)
                if np.any(take & (relative > tolerance * (1 + 1e-10))):
                    raise ValueError("independent acceptance violates tolerance")
                rows = len(norm)
                high_vectors = rows * 3 * ceil(original_k / 128)
                low_vectors = rows * 3 * ceil(original_k / 256)
                expected = {
                    "rows": rows,
                    "accepted_rows": int(take.sum()),
                    "oracle_accepted_rows": int((relative <= tolerance).sum()),
                    "actual_outputs": weight.shape[1],
                    "uniform_high_vectors": high_vectors,
                    "uniform_low_vectors": low_vectors,
                    "adaptive_vectors": low_vectors
                    + int((~take).sum()) * 3 * ceil(original_k / 128),
                    "oracle_vectors": low_vectors
                    + int((relative > tolerance).sum()) * 3 * ceil(original_k / 128),
                    "source_residual_value_visits_shared_across_N": high.size,
                    "output_norm_value_visits": lo.size,
                    "raw_source_hold_bytes_for_sample": high.size * 2,
                    "low_result_hold_bytes_for_window": lo.size * 4,
                    "uniform_low_violating_rows": int((relative > tolerance).sum()),
                }
                row = declared[(window, mode, tolerance)]
                for key, value in expected.items():
                    if row[key] != value:
                        raise ValueError(f"physical decision/count changed: {key}")
                maximum = float(relative.max()) if np.isfinite(relative).all() else None
                if maximum is None:
                    if row["maximum_true_relative_error"] is not None:
                        raise ValueError("undefined error denominator hidden")
                else:
                    same(row["maximum_true_relative_error"], maximum)
                verified += 1
            if not np.array_equal(
                saved[f"window{window}_{mode}_accepted"], np.stack(masks)
            ):
                raise ValueError("accepted mask changed")
    return verified
