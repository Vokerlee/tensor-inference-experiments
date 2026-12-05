"""Independent one-sided post-transform quantization, work and output replay.

Reuses previously independent FP32 transforms/metric verification. No new
producer quantizer, radix splitter, dot executor or tile assembler is imported.
"""

import numpy as np
import torch

from array_evidence_audit import array_identity
from audit_winograd_precision_control import transform, verify_metric


LIMITS = {"a14w8": (8191, 127), "a32639w8": (32639, 127), "a8w32639": (127, 32639)}


def encode_limit(values, limit):
    peak = np.max(np.abs(values), axis=-1)
    ideal = peak.astype(np.float64) / limit
    ideal[peak == 0] = 1
    step = ideal.astype(np.float32)
    below = step.astype(np.float64) < ideal
    step[below] = np.nextafter(step[below], np.float32(np.inf))
    assert np.isfinite(step).all() and (step >= np.finfo(np.float32).tiny).all()
    assert (step.astype(np.float64) * limit >= peak).all()
    codes = np.round(np.divide(values, step[..., None], dtype=np.float32)).astype(
        np.int32
    )
    assert np.abs(codes).max(initial=0) <= limit
    return codes, step


def parts256(values):
    byte = np.bitwise_and(values, 255)
    low = np.where(byte >= 128, byte - 256, byte)
    high = np.floor_divide(values - low, 256)
    assert (
        min(low.min(initial=0), high.min(initial=0)) >= -128
        and max(low.max(initial=0), high.max(initial=0)) <= 127
    )
    return low, high


def expected_work(lhs, rhs):
    left, right = parts256(lhs), parts256(rhs)
    pairs = np.zeros((2, 2), np.int64)
    banks = 0
    for plane in range(lhs.shape[0]):
        present = np.array(
            [np.count_nonzero(np.any(p[plane] != 0, axis=1)) for p in left], np.int64
        )
        for first in range(0, rhs.shape[2], 128):
            weight_present = np.array(
                [np.any(p[plane, :, first : first + 128]) for p in right], np.int64
            )
            pairs += np.outer(present, weight_present)
            banks += int(weight_present.sum()) * 32768
    assert pairs[1, 1] == 0
    return dict(
        issued_vectors=int(pairs.sum()),
        digit_pair_vectors=pairs.tolist(),
        prepared_digit_bank_bytes=banks,
        integer_group_values_checked=lhs.shape[0] * lhs.shape[1] * rhs.shape[2],
    )


def replay(patches, weights, bias, case):
    key = case["key"]
    limits = LIMITS[key]
    assert (case["source_code_limit"], case["weight_code_limit"]) == limits
    source, kernel = transform(patches, weights)
    accumulator = None
    checked = 0
    assert len(case["groups"]) == (source.shape[2] + 255) // 256
    for group, first in enumerate(range(0, source.shape[2], 256)):
        lhs, source_step = encode_limit(source[:, :, first : first + 256], limits[0])
        rhs_rows, weight_step = encode_limit(
            kernel[:, first : first + 256].transpose(0, 2, 1), limits[1]
        )
        rhs = rhs_rows.transpose(0, 2, 1)
        integer = lhs.astype(np.float64) @ rhs.astype(np.float64)
        assert (
            np.equal(integer, np.rint(integer)).all()
            and np.abs(integer).max(initial=0) < 2**31
        )
        integer = integer.astype(np.int32)
        actual = dict(
            channel_start=first,
            source_codes=array_identity(lhs),
            weight_codes=array_identity(rhs),
            source_steps=array_identity(source_step),
            weight_steps=array_identity(weight_step),
            integer_output_identity=array_identity(integer),
            **expected_work(lhs, rhs)
        )
        assert actual == case["groups"][group]
        partial = integer.astype(np.float32) * source_step[:, :, None]
        partial = partial * weight_step[:, None, :]
        accumulator = partial if accumulator is None else accumulator + partial
        checked += integer.size
    a = torch.tensor([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=torch.float32)
    grid = (
        torch.from_numpy(accumulator)
        .reshape(4, 4, 4 * len(patches), len(weights))
        .permute(2, 3, 0, 1)
    )
    pieces = (a @ grid @ a.T).numpy()
    result = np.empty((len(patches), len(weights), 4, 4), np.float32)
    for tile, (y, x) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
        result[:, :, y : y + 2, x : x + 2] = pieces[
            tile * len(patches) : (tile + 1) * len(patches)
        ]
    if bias is not None:
        result += bias[None, :, None, None]
    assert array_identity(result) == case["output_identity"]
    return result, checked


def check_case(patches, weights, bias, reference, case, saved):
    result, checked = replay(patches, weights, bias, case)
    key = case["key"]
    verify_metric(
        result,
        reference,
        case,
        {key + "_region_squared_error": saved[key + "-region-error-squared"]},
    )
    return checked, result.size
