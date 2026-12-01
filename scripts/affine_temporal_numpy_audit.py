"""Independent NumPy legality, work and FP32 checks for affine F2 screens."""

import numpy as np

from cache_moment_numpy_audit import quantize


LIMIT = 1 << 24


def encoded_weights(weight):
    outputs, channels = weight.shape[:2]
    planes = weight.transpose(2, 3, 4, 1, 0).reshape(3, 9 * channels, outputs)
    grouped = np.pad(planes, ((0, 0), (0, (-9 * channels) % 256), (0, 0))).reshape(
        3, -1, 256, outputs
    )
    maximum = np.max(np.abs(grouped), axis=(0, 2))
    _, power = np.frexp(maximum)
    exponents = power.astype(np.int32) - 6
    exponents += maximum > np.ldexp(np.full_like(maximum, 63), exponents)
    exponents = np.where(maximum > 0, exponents, 0).astype(np.int32)
    codes = np.rint(np.ldexp(grouped, -exponents[None, :, None])).astype(np.int64)
    return codes, exponents


def pair_cost(first, second):
    return np.any(first != 0, axis=-1).astype(np.int64) + (
        np.any(second != 0, axis=-1) & np.any(first != second, axis=-1)
    )


def source_data(codes, exponents):
    grouped = codes.reshape(4, codes.shape[1], -1, 256).astype(np.int64)
    active = np.any(grouped != 0, axis=-1)
    anchor = np.min(np.where(active, exponents, 1000), axis=0)
    anchor = np.where(np.any(active, axis=0), anchor, 0)
    shifts = np.where(active, exponents - anchor[None], 0)
    aligned = np.left_shift(grouped, np.clip(shifts, 0, 31)[..., None])
    a, b, c, d = aligned
    transformed = np.stack((a - c, b + c, c - b, b - d))
    aligned_maxima = np.max(np.abs(aligned), axis=-1)
    strict = np.all(shifts <= 31, axis=0) & (np.max(aligned_maxima, axis=0) <= 127)
    ordinary = strict & (np.max(np.abs(transformed), axis=(0, 3)) <= 127)
    a, b, c, d = grouped
    direct = pair_cost(a, b) + pair_cost(b, c) + pair_cost(c, d)
    ea, eb, ec = exponents[:3]
    eab, ecb = np.minimum(ea, eb), np.minimum(ec, eb)
    difference0 = np.left_shift(a, np.clip(ea - eab, 0, 1)[..., None]) - np.left_shift(
        b, np.clip(eb - eab, 0, 1)[..., None]
    )
    difference1 = np.left_shift(c, np.clip(ec - ecb, 0, 1)[..., None]) - np.left_shift(
        b, np.clip(eb - ecb, 0, 1)[..., None]
    )
    five_core = (
        np.any(difference0 != 0, axis=-1).astype(np.int64)
        + np.any(difference1 != 0, axis=-1)
        + active[1]
        + pair_cost(c, d)
    )
    five_allowed = (
        (np.abs(ea - eb) <= 1)
        & (np.abs(ec - eb) <= 1)
        & np.all(active[:3], axis=0)
        & (np.max(np.abs(difference0), axis=-1) <= 127)
        & (np.max(np.abs(difference1), axis=-1) <= 127)
        & (five_core < direct)
    )
    return (
        grouped,
        anchor,
        transformed,
        aligned_maxima,
        strict,
        ordinary,
        direct,
        five_allowed,
        five_core,
        np.all(shifts <= 31, axis=0),
    )


def centered(values, axis):
    low, high = np.min(values, axis=axis), np.max(values, axis=axis)
    offset = np.floor_divide(low + high, 2)
    offset = np.where((low >= -127) & (high <= 127), 0, offset)
    return values - np.expand_dims(offset, axis), offset


def fp32_allowed(transformed, shifted, offsets, maxima, weights, right, weight_offsets):
    original_l1 = np.max(np.sum(np.abs(weights), axis=2), axis=-1)
    transformed_l1 = np.max(
        np.sum(np.abs(right + weight_offsets[:, :, None]), axis=2), axis=-1
    )
    centered_l1 = np.max(np.sum(np.abs(right), axis=2), axis=-1)
    core = np.max(np.abs(shifted), axis=-1) * centered_l1[:, None]
    first = np.abs(offsets) * np.max(np.abs(np.sum(right, axis=2)), axis=-1)[:, None]
    second = (
        np.abs(np.sum(transformed, axis=-1))
        * np.max(np.abs(weight_offsets), axis=-1)[:, None]
    )
    products = np.max(np.abs(transformed), axis=-1) * transformed_l1[:, None]
    direct = np.stack(
        [
            np.sum(maxima[index : index + 3] * original_l1[:, None], axis=0)
            for index in range(2)
        ]
    )
    return (
        np.all(core + first <= LIMIT, axis=0)
        & np.all(second <= LIMIT, axis=0)
        & np.all(products <= LIMIT, axis=0)
        & np.all(direct <= LIMIT, axis=0)
        & (2 * products[0] + products[1] + products[2] <= LIMIT)
        & (products[1] + products[2] + 2 * products[3] <= LIMIT)
    )


def verify_fp32(
    codes,
    exponents,
    weights,
    weight_exponents,
    anchor,
    shifted,
    offsets,
    right,
    weight_offsets,
    selected,
):
    checked = 0
    for group in range(selected.shape[1]):
        rows = np.flatnonzero(selected[:, group])
        if not len(rows):
            continue
        left = shifted[:, rows, group].astype(np.float32)
        rhs = right[:, group].astype(np.float32)
        offset = offsets[:, rows, group].astype(np.float32)
        core = left @ rhs
        first = offset[..., None] * np.sum(rhs, axis=1)[:, None]
        total = np.sum(left, axis=-1) + 256 * offset
        second = total[..., None] * weight_offsets[:, group, None].astype(np.float32)
        p0, p1, p2, p3 = (core + first) + second
        numerator = np.stack((2 * p0 + p1 + p2, p1 - p2 - 2 * p3), axis=1)
        actual = np.ldexp(
            numerator,
            anchor[rows, group, None, None] + weight_exponents[group, None, None] - 1,
        )
        expected = []
        for output in range(2):
            partials = []
            for tap in range(3):
                dot = codes[output + tap, rows, group].astype(np.float32) @ weights[
                    tap, group
                ].astype(np.float32)
                partials.append(
                    np.ldexp(
                        dot,
                        exponents[output + tap, rows, group, None]
                        + weight_exponents[group, None],
                    )
                )
            expected.append((partials[0] + partials[1]) + partials[2])
        expected = np.stack(expected, axis=1)
        if actual.dtype != np.float32 or actual.tobytes() != expected.tobytes():
            raise ValueError(
                f"actual FP32 rewritten/direct product bytes differ, maxerror={np.max(np.abs(actual-expected))}"
            )
        checked += len(rows)
    return checked


def audit_call(call, sample, weight, rows, arrays, schema, wider):
    source = sample["source"].astype(np.float64)
    channels = call["input_shape"][1]
    source = (
        source.reshape(*source.shape[:-1], channels, 3, 3)
        .transpose(0, 1, 2, 4, 5, 3)
        .reshape(*source.shape[:-1], 9 * channels)
    )
    weight_codes, weight_exponents = encoded_weights(weight)
    checked = 0
    for pair, values in enumerate(source):
        padded = np.pad(values, ((0, 0), (0, 0), (0, (-values.shape[-1]) % 256)))
        q, e = quantize(padded.reshape(4, len(values[0]), -1, 256), 8)
        q = q.astype(np.int64)
        np.testing.assert_array_equal(
            arrays[f"pair{pair}-codes"], q.reshape(padded.shape)
        )
        np.testing.assert_array_equal(arrays[f"pair{pair}-exponents"], e)
        (
            grouped,
            anchor,
            transformed,
            maxima,
            strict,
            ordinary,
            direct,
            five_allowed,
            five_core,
            valid_alignment,
        ) = source_data(q.reshape(padded.shape), e)
        np.testing.assert_array_equal(arrays[f"pair{pair}-direct-vectors"], direct)
        ordinary_core = np.sum(np.any(transformed != 0, axis=-1), axis=0)
        for window, first_column in enumerate(range(0, weight.shape[0], 128)):
            w = weight_codes[..., first_column : first_column + 128]
            we = weight_exponents[:, first_column : first_column + 128]
            a, b, c = w
            transformed_weights = np.stack((a, a + b + c, a - b + c, c))
            right, wo = centered(transformed_weights, 2)
            weight_legal = np.max(np.abs(right), axis=(0, 2, 3)) <= 127
            original_weight_legal = (
                np.max(np.abs(transformed_weights), axis=(0, 2, 3)) <= 127
            )
            five_weights = np.max(np.abs(a + b), axis=(1, 2)) <= 127
            ordinary_work = np.where(
                ordinary & original_weight_legal[None], ordinary_core, direct
            )
            five_work = np.where(five_allowed & five_weights[None], five_core, direct)
            baseline = np.minimum(direct, np.minimum(ordinary_work, five_work))
            prefix = f"pair{pair}-window{window}"
            np.testing.assert_array_equal(arrays[prefix + "-union-vectors"], baseline)
            if schema >= 2:
                for field, value in (
                    ("weight-offsets", wo),
                    ("weight-sums", right.sum(2)),
                    ("weight-eligible", weight_legal),
                    ("weight-ordinary-eligible", original_weight_legal),
                ):
                    np.testing.assert_array_equal(arrays[prefix + "-" + field], value)
            for mode in ("sum-only", "all-planes"):
                left, offset = centered(transformed, -1)
                if mode == "sum-only":
                    offset[[0, 2, 3]] = 0
                    left = transformed - offset[..., None]
                fits = np.max(np.abs(left), axis=(0, 3)) <= 127
                strict_legal = strict & fits
                core = np.sum(np.any(left != 0, axis=-1), axis=0)
                correction = np.sum(offset != 0, axis=0)
                eligible = strict_legal.copy()
                if wider:
                    eligible = (
                        fits
                        & valid_alignment
                        & (
                            strict
                            | (
                                weight_legal[None]
                                & fp32_allowed(
                                    transformed, left, offset, maxima, w, right, wo
                                )
                            )
                        )
                    )
                source_selected = (
                    strict_legal & original_weight_legal[None] & (core < baseline)
                )
                source_work = np.where(source_selected, core, baseline)
                weight_modes = (
                    ("original-weights", "affine-weights")
                    if schema >= 2
                    else ("original-weights",)
                )
                for weight_mode in weight_modes:
                    shifted_weights = weight_mode == "affine-weights"
                    allowed = weight_legal if shifted_weights else original_weight_legal
                    selected = eligible & allowed[None] & (core < baseline)
                    actual_work = np.where(selected, core, baseline)
                    corrections = np.where(selected, correction, 0)
                    weight_corrections = np.zeros_like(correction)
                    if shifted_weights:
                        weight_corrections = np.where(
                            selected,
                            np.sum(
                                (transformed.sum(-1) != 0)
                                & np.any(wo != 0, axis=-1)[:, None],
                                axis=0,
                            ),
                            0,
                        )
                    tag = (
                        prefix + "-" + mode + ("-" + weight_mode if schema >= 2 else "")
                    )
                    fields = [
                        ("selected", selected),
                        ("offsets", offset),
                        ("core-vectors", core),
                        ("correction-vectors", correction),
                    ]
                    if schema >= 2:
                        # Stored counts before selection are intentionally unmasked.
                        all_weight_corrections = (
                            np.sum(
                                (transformed.sum(-1) != 0)
                                & np.any(wo != 0, axis=-1)[:, None],
                                axis=0,
                            )
                            if shifted_weights
                            else np.zeros_like(correction)
                        )
                        fields.append(
                            (
                                "weight-correction-vectors",
                                np.where(selected, all_weight_corrections, 0),
                            )
                        )
                    if schema >= 3:
                        fields += [
                            ("numerically-admissible", eligible),
                            ("aligned-maxima", maxima),
                        ]
                    for field, value in fields:
                        # Worker stores source correction counts before selection, weight counts after it.
                        np.testing.assert_array_equal(arrays[tag + "-" + field], value)
                    matches = [
                        row
                        for row in rows
                        if row["pair"] == pair
                        and row["window"] == window
                        and row["mode"] == mode
                        and row.get("weight_mode", "original-weights") == weight_mode
                    ]
                    if len(matches) != 1:
                        raise ValueError("unique matched row/policy record required")
                    row = matches[0]
                    expected = {
                        "row_k_groups": selected.size,
                        "additional_affine_rows": int(selected.sum()),
                        "direct_reuse_vectors": int(direct.sum()),
                        "ordinary_four_vectors": int(ordinary_work.sum()),
                        "five_vectors": int(five_work.sum()),
                        "strong_union_vectors": int(baseline.sum()),
                        "affine_union_vectors": int(actual_work.sum()),
                        "saved_vectors": int((baseline - actual_work).sum()),
                        "correction_vector_updates": int(corrections.sum()),
                        "extra_candidate_gemms": 0,
                        "correction_scalar_multiplies": int(
                            (corrections + weight_corrections).sum()
                        )
                        * w.shape[-1],
                        "prepared_weight_sum_capacity_bytes": 4
                        * w.shape[1]
                        * w.shape[-1]
                        * 4,
                    }
                    if schema == 1:
                        expected["source_minmax_values_examined"] = transformed.size
                    if schema >= 2:
                        expected.update(
                            prepared_weight_offset_capacity_bytes=(
                                4 * w.shape[1] * w.shape[-1] * 2
                                if shifted_weights
                                else 0
                            ),
                            source_sum_reduction_values_per_window=(
                                transformed.size if shifted_weights else 0
                            ),
                            reference_source_minmax_values_per_window=transformed.size,
                        )
                        expected.update(
                            source_affine_vectors=int(source_work.sum()),
                            incremental_saved_over_source_affine=int(
                                (source_work - actual_work).sum()
                            ),
                            weight_correction_vector_updates=int(
                                weight_corrections.sum()
                            ),
                        )
                    if schema >= 3:
                        strict_work = np.where(
                            strict_legal & allowed[None] & (core < baseline),
                            core,
                            baseline,
                        )
                        expected.update(
                            strict_joint_affine_vectors=int(strict_work.sum()),
                            incremental_saved_over_strict_joint=int(
                                (strict_work - actual_work).sum()
                            ),
                        )
                    for field, value in expected.items():
                        if row[field] != value:
                            raise ValueError(
                                "independent affine count differs: " + field
                            )
                    proof_right, proof_offset = (
                        (right, wo)
                        if shifted_weights
                        else (transformed_weights, np.zeros_like(wo))
                    )
                    checked += verify_fp32(
                        grouped,
                        e,
                        w,
                        we,
                        anchor,
                        left,
                        offset,
                        proof_right,
                        proof_offset,
                        selected,
                    )
    return {
        "layer": call["layer"],
        "policies": len(rows),
        "bit_exact_rewritten_rows": checked,
    }
