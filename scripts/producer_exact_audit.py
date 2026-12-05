"""Independent producer-grid, lattice and output replay.

No producer quantizer, shift/transform graph, normalizer, float bit codec or
executor is imported. Existing independent post-transform/metric audit helpers
are reused. Binary64 dots are offline exact integer checks, never runtime work.
"""

import numpy as np
import torch

from array_evidence_audit import array_identity
from audit_winograd_precision_control import expected_work as narrow_work
from audit_winograd_precision_control import transform, verify_metric
from one_sided_post_audit import encode_limit, expected_work


B = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int32)


def pot_exponents(maximum):
    """Independent containing powers of two for finite symmetric INT8 values."""
    active = maximum > 0
    result = np.zeros(maximum.shape, np.int32)
    result[active] = np.ceil(np.log2(maximum[active].astype(np.float64) / 127)).astype(
        np.int32
    )
    assert np.all(np.ldexp(np.full(maximum.shape, 127.0), result) >= maximum)
    return result


def pixel_codes(patches, group=128):
    regions, channels, height, width = patches.shape
    padded = np.pad(patches, ((0, 0), (0, (-channels) % group), (0, 0), (0, 0)))
    grouped = padded.reshape(regions, -1, group, height, width)
    exponents = pot_exponents(np.abs(grouped).max(2))
    code = np.rint(np.ldexp(grouped, -exponents[:, :, None])).astype(np.int8)
    return code.reshape(padded.shape), exponents


def windows(values):
    """Tile-major order, written directly rather than transposing producer rows."""
    return np.concatenate(
        [
            values[:, :, y : y + 4, x : x + 4]
            for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))
        ]
    )


def align(codes, exponents, group):
    rows, channels = codes.shape[:2]
    grouped = codes.reshape(rows, channels // group, group, 4, 4)
    active = np.any(grouped != 0, axis=2)
    minimum = np.where(active, exponents, 10000).min((-2, -1))
    maximum = np.where(active, exponents, -10000).max((-2, -1))
    live = active.any((-2, -1))
    reference = np.where(live, np.maximum(minimum, maximum - 6), 0).astype(np.int32)
    shift = np.where(active, exponents - reference[:, :, None, None], 0)
    # All inputs have at most seven bits. Binary64 power-of-two alignment and
    # nearest-even conversion exactly replay the bounded integer shift contract.
    aligned = np.rint(np.ldexp(grouped.astype(np.float64), shift[:, :, None])).astype(
        np.int32
    )
    changed = np.ldexp(
        aligned.astype(np.float64), reference[:, :, None, None, None]
    ) != np.ldexp(grouped.astype(np.float64), exponents[:, :, None])
    spread = np.where(live, maximum - minimum, 0)
    return (
        aligned.reshape(codes.shape),
        reference,
        dict(
            source_values_changed_by_alignment=int(changed.sum()),
            active_scale_cells=int(active.sum()),
            source_positions_requiring_right_shift=int(((shift < 0) & active).sum()),
            scale_spread_histogram={
                str(int(k)): int(v)
                for k, v in zip(*np.unique(spread, return_counts=True))
            },
            maximum_scale_spread=int(spread.max()),
        ),
    )


def integer_planes(values):
    transformed = B @ values @ B.T
    return transformed.transpose(2, 3, 0, 1).reshape(16, len(values), values.shape[1])


def prepare(patches):
    code, exponent = pixel_codes(patches)
    return prepare_encoded(patches, code, exponent)


def prepare_encoded(patches, code, exponent):
    """Independent downstream replay of supplied producer codes and metadata."""
    wc = windows(code)
    we = windows(exponent)
    wc = np.pad(wc, ((0, 0), (0, (-wc.shape[1]) % 256), (0, 0), (0, 0)))
    we = np.pad(we, ((0, 0), (0, (-we.shape[1]) % 2), (0, 0), (0, 0)))
    # Join both128-channel producer cells before the spatial common-K range.
    shape = (len(wc), -1, 2, 128, 4, 4)
    active = np.any(wc.reshape(shape) != 0, axis=3)
    meta = we.reshape(len(wc), -1, 2, 4, 4)
    minimum = np.where(active, meta, 10000).min((2, 3, 4))
    maximum = np.where(active, meta, -10000).max((2, 3, 4))
    live = active.any((2, 3, 4))
    ref = np.where(live, np.maximum(minimum, maximum - 6), 0).astype(np.int32)
    shift = np.where(active, meta - ref[:, :, None, None, None], 0)
    grouped = wc.reshape(shape)
    aligned = np.rint(
        np.ldexp(grouped.astype(np.float64), shift[:, :, :, None])
    ).astype(np.int32)
    changed = np.ldexp(
        aligned.astype(np.float64), ref[:, :, None, None, None, None]
    ) != np.ldexp(grouped.astype(np.float64), meta[:, :, :, None])
    spread = np.where(live, maximum - minimum, 0)
    stats = dict(
        source_window_allocated_values=wc.size,
        source_values_changed_by_alignment=int(changed.sum()),
        active_scale_cells=int(active.sum()),
        source_positions_requiring_right_shift=int(((shift < 0) & active).sum()),
        scale_spread_histogram={
            str(int(k)): int(v) for k, v in zip(*np.unique(spread, return_counts=True))
        },
        maximum_scale_spread=int(spread.max()),
    )
    planes = integer_planes(aligned.reshape(wc.shape))
    real = np.ldexp(code.astype(np.float32), np.repeat(exponent, 128, axis=1))[
        :, : patches.shape[1]
    ]
    return code, exponent, wc, we, planes, ref, real, stats


def normalize(codes, exponents):
    grouped = codes.reshape(*codes.shape[:2], -1, 256)
    divisor = np.gcd.reduce(np.abs(grouped), axis=-1)
    lowbit = divisor & -divisor
    shift = np.zeros(divisor.shape, np.int32)
    nonzero = divisor != 0
    shift[nonzero] = np.log2(lowbit[nonzero]).astype(np.int32)
    result = np.floor_divide(
        grouped, np.left_shift(np.ones_like(shift), shift)[..., None]
    )
    ref = np.where(nonzero, exponents + shift, 0).astype(np.int32)
    stats = dict(
        rows=divisor.size,
        zero_rows=int((~nonzero).sum()),
        rows_with_removed_common_bits=int((shift != 0).sum()),
        common_shift_histogram={
            str(int(k)): int(v) for k, v in zip(*np.unique(shift, return_counts=True))
        },
        input_code_values=codes.size,
    )
    return result.reshape(codes.shape).astype(np.int32), ref, stats


def float_lattice(values):
    """Numeric frexp decomposition; no FP32 bit fields or producer codec."""
    codes = np.empty(values.shape, np.int32)
    references = []
    for first in range(0, values.shape[-1], 256):
        current = values[..., first : first + 256].astype(np.float64)
        fraction, exponent = np.frexp(current)
        mantissa = np.abs(np.ldexp(fraction, 24)).astype(np.int64)
        lowbit = mantissa & -mantissa
        shift = np.zeros(mantissa.shape, np.int32)
        active = mantissa != 0
        shift[active] = np.log2(lowbit[active]).astype(np.int32)
        least = exponent - 24 + shift
        ref = np.where(active, least, 10000).min(-1)
        ref = np.where(active.any(-1), ref, 0).astype(np.int32)
        scaled = np.ldexp(current, -ref[..., None])
        assert (
            np.all(scaled == np.rint(scaled)) and np.abs(scaled).max(initial=0) <= 32639
        )
        codes[..., first : first + 256] = scaled.astype(np.int32)
        references.append(ref)
    return codes, np.stack(references, axis=-1)


def requantize(wc, we):
    aligned, reference, _ = align(wc, we, 128)
    planes = integer_planes(aligned)
    groups = planes.reshape(16, len(wc), -1, 128)
    maximum = np.abs(groups).max(-1)
    need = reference[None] + pot_exponents(maximum)
    active = maximum != 0
    need = np.where(active, need, -10000).reshape(16, len(wc), -1, 2)
    exponent = need.max(-1)
    exponent = np.where(active.reshape(16, len(wc), -1, 2).any(-1), exponent, 0).astype(
        np.int32
    )
    shift = np.where(active, reference[None] - np.repeat(exponent, 2, axis=-1), 0)
    codes = np.rint(np.ldexp(groups.astype(np.float64), shift[..., None])).astype(
        np.int32
    )
    return codes.reshape(planes.shape), exponent


def inverse(accumulator, bias):
    a = torch.tensor([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=torch.float32)
    rows = accumulator.shape[1] // 4
    grid = torch.from_numpy(accumulator).reshape(4, 4, 4 * rows, -1).permute(2, 3, 0, 1)
    pieces = (a @ grid @ a.T).numpy()
    result = np.empty((rows, accumulator.shape[-1], 4, 4), np.float32)
    for tile, (y, x) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
        result[:, :, y : y + 2, x : x + 2] = pieces[tile * rows : (tile + 1) * rows]
    if bias is not None:
        result += bias[None, :, None, None]
    return result


def check_operator(patches, weights, bias, reference, operator, saved):
    code, exponent, wc, we, planes, ref, real, stats = prepare(patches)
    producer = operator["producer"]
    assert array_identity(code) == producer["producer_codes"]
    assert array_identity(exponent) == producer["producer_exponents"]
    assert array_identity(planes) == producer["transformed_code_identity"]
    assert array_identity(ref) == producer["common_exponent_identity"]
    assert all(producer[k] == v for k, v in stats.items())
    np.testing.assert_array_equal(saved["producer-exponents"], exponent)
    np.testing.assert_array_equal(saved["common-exponents"], ref)
    source, kernel = transform(real, weights)
    expanded = np.broadcast_to(ref[None], (16, *ref.shape))
    trim, te, trim_stats = normalize(planes, expanded)
    exact, ee = float_lattice(source)
    req, re = requantize(wc, we)
    integer_count = output_count = 0
    outputs = {}
    for case in operator["cases"]:
        key = case["key"]
        accumulator = None
        if key == "exact-producer-trim":
            assert case["statistics"] == trim_stats
            np.testing.assert_array_equal(saved[key + "-exponents"], te)
        if key == "producer-float-exactpack":
            assert case["statistics"] == dict(decoded_fp32_coefficients=source.size)
            np.testing.assert_array_equal(saved[key + "-exponents"], ee)
        for group, first in enumerate(range(0, weights.shape[1], 256)):
            stop = min(first + 256, weights.shape[1])
            record = case["groups"][group]
            rhs_rows, ws = encode_limit(kernel[:, first:stop].transpose(0, 2, 1), 127)
            rhs = rhs_rows.transpose(0, 2, 1)
            actual = dict(
                channel_start=first,
                weight_codes=array_identity(rhs),
                weight_steps=array_identity(ws),
            )
            if key == "producer-float":
                lhs = source[:, :, first:stop]
                product = lhs.astype(np.float64) @ rhs.astype(np.float64)
                actual.update(
                    source_float_coefficients=array_identity(lhs),
                    binary64_product_identity=array_identity(product),
                    validation_dot_values=product.size,
                )
                partial = product.astype(np.float32)
            else:
                if key in ("producer-float-post8", "producer-float-post32639"):
                    lhs, ss = encode_limit(
                        source[:, :, first:stop],
                        127 if key.endswith("post8") else 32639,
                    )
                    actual["source_steps"] = array_identity(ss)
                    se = None
                else:
                    cs, exps = {
                        "exact-producer-digits": (planes, expanded),
                        "exact-producer-trim": (trim, te),
                        "producer-float-exactpack": (exact, ee),
                        "producer-requant8": (req, re),
                    }[key]
                    lhs, se = cs[:, :, first:stop], exps[:, :, group]
                    actual["source_exponents"] = array_identity(se)
                actual["source_codes"] = array_identity(lhs)
                product = lhs.astype(np.float64) @ rhs.astype(np.float64)
                assert (
                    np.equal(product, np.rint(product)).all()
                    and np.abs(product).max(initial=0) < 2**31
                )
                integer = product.astype(np.int32)
                if key == "producer-float-post8":
                    actual.update(narrow_work(lhs, rhs))
                else:
                    actual.update(
                        expected_work(lhs, rhs),
                        integer_output_identity=array_identity(integer),
                    )
                integer_count += product.size
                partial = integer.astype(np.float32)
                partial = (
                    partial * ss[:, :, None]
                    if se is None
                    else np.ldexp(partial, se[:, :, None])
                )
            assert record == actual, (
                key,
                first,
                {k for k in actual if actual[k] != record.get(k)},
            )
            partial = partial * ws[:, None, :]
            accumulator = partial if accumulator is None else accumulator + partial
        output = inverse(accumulator, bias)
        assert array_identity(output) == case["output_identity"], key
        verify_metric(
            output,
            reference,
            case,
            {key + "_region_squared_error": saved[key + "-region-error-squared"]},
        )
        outputs[key] = output
        output_count += output.size
    identical = np.array_equal(
        outputs["exact-producer-digits"], outputs["producer-float"]
    )
    assert identical == operator["candidate_same_code_float_identical"]
    return integer_count, output_count
