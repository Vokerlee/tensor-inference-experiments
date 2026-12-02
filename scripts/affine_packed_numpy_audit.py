"""Independently rebuild packed affine outputs, guards and work in NumPy.

No policy, tensor engine, Torch or packed-execution implementation is imported.
Existing independent source geometry and sufficient FP32 bounds are reused.
"""

"""Independent integer/FP32 oracle for conditional bank-compatible replays.

Uses NumPy only. Imports earlier independent bounded-integer reductions,
never the packing, affine policy or convolution implementation.
"""

import numpy as np

from affine_temporal_numpy_audit import centered, fp32_allowed, source_data


def direct_output(codes, exponents, weights, weight_exponents):
    groups = weights.shape[1] // 256
    result = None
    for group in range(groups):
        first = group * 256
        receiving = weights[:, first : first + 256].astype(np.int64)
        partials = []
        for output in range(2):
            taps = []
            for tap in range(3):
                dot = (
                    codes[output + tap, :, first : first + 256].astype(np.int64)
                    @ receiving[tap]
                )
                taps.append(
                    np.ldexp(
                        dot.astype(np.float32),
                        exponents[output + tap, :, group, None]
                        + weight_exponents[group, None],
                    )
                )
            partials.append((taps[0] + taps[1]) + taps[2])
        value = np.stack(partials, axis=1)
        result = value if result is None else result + value
    return result


def audit_map(mapping, columns, optimal=False, weights=None):
    groups, windows, lanes = mapping.shape
    if lanes != 128 or not np.all(mapping % 128 == np.arange(128)):
        raise ValueError("bank assignment changed")
    if not np.all(
        np.sort(mapping.reshape(groups, -1), axis=1) == np.arange(windows * 128)
    ):
        raise ValueError("map lost or repeated columns")
    if not columns <= windows * 128 < columns + 128:
        raise ValueError("map output padding changed")
    if optimal:
        # Rebuild the per-bank finite assignment optimum from original weights.
        for group in range(groups):
            current = weights[:, group * 256 : (group + 1) * 256].astype(np.int64)
            padded = np.pad(current, ((0, 0), (0, 0), (0, windows * 128 - columns)))
            u, v, w = padded
            transformed = np.stack((u, u + v + w, u - v + w, w))
            a = np.all(transformed.max(1) - transformed.min(1) <= 254, axis=0)
            b = np.max(np.abs(u + v), axis=0) <= 127
            a_count = a.reshape(windows, 128).sum(0).min()
            b_count = b.reshape(windows, 128).sum(0).min()
            union = (a | b).reshape(windows, 128).sum(0).min()
            wanted = 6 * windows - 2 * a_count - min(b_count, union - a_count)
            assigned = mapping[group]
            aa = np.all(a[assigned], axis=1)
            bb = np.all(b[assigned], axis=1)
            actual = np.where(aa, 4, np.where(bb, 5, 6)).sum()
            if actual != wanted:
                raise ValueError("mixed static assignment is not optimal")


def work(codes, exponents, weights, permutation=None):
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
    ) = source_data(codes, exponents)
    shifted, offsets = centered(transformed, -1)
    fits = np.max(np.abs(shifted), axis=(0, 3)) <= 127
    core = np.any(shifted != 0, axis=-1).sum(0)
    ordinary_core = np.any(transformed != 0, axis=-1).sum(0)
    columns = weights.shape[2]
    windows = (columns + 127) // 128
    result = {
        key: 0
        for key in (
            "issued_partial_vectors",
            "direct_reuse_partial_vectors",
            "strong_union_partial_vectors",
            "affine_selected_rows",
            "ordinary_four_selected_rows",
            "affine_correction_vector_updates",
            "affine_weight_correction_vector_updates",
            "integer_epilogue_rows",
            "integer_core_conversion_values",
            "integer_output_conversion_values",
        )
    }
    for group in range(weights.shape[1] // 256):
        for window in range(windows):
            ids = (
                np.arange(window * 128, min((window + 1) * 128, columns))
                if permutation is None
                else permutation[group, window]
            )
            q = np.pad(
                weights[:, group * 256 : (group + 1) * 256].astype(np.int64),
                ((0, 0), (0, 0), (0, windows * 128 - columns)),
            )[:, :, ids]
            u, v, w = q
            transformed_weights = np.stack((u, u + v + w, u - v + w, w))[:, None]
            right, wo = centered(transformed_weights, 2)
            weight_legal = np.max(np.abs(right)) <= 127
            ordinary_weight = np.max(np.abs(transformed_weights)) <= 127
            five_weight = np.max(np.abs(u + v)) <= 127
            d = direct[:, group]
            ordinary_work = np.where(
                ordinary[:, group] & ordinary_weight, ordinary_core[:, group], d
            )
            five_work = np.where(
                five_allowed[:, group] & five_weight, five_core[:, group], d
            )
            baseline = np.minimum(d, np.minimum(ordinary_work, five_work))
            safe = fp32_allowed(
                transformed[:, :, group : group + 1],
                shifted[:, :, group : group + 1],
                offsets[:, :, group : group + 1],
                maxima[:, :, group : group + 1],
                q[:, None],
                right,
                wo,
            )[:, 0]
            legal = (
                fits[:, group] & valid_alignment[:, group] & (strict[:, group] | safe)
            )
            selected = legal & weight_legal & (core[:, group] < baseline)
            four = (
                ordinary[:, group]
                & ordinary_weight
                & (ordinary_work < np.minimum(d, five_work))
                & ~selected
            )
            fast = selected | four
            remaining = ~fast
            use_five = remaining & five_allowed[:, group] & five_weight
            # Count actual four-plane source activity and zero-weight gating.
            issued = int(
                np.sum(
                    np.any(shifted[:, fast, group] != 0, axis=-1)
                    & np.any(right[:, 0] != 0, axis=(1, 2))[:, None]
                )
            )
            # Five's three shared products plus its unchanged two-output tail.
            ea, eb, ec = exponents[:3, :, group]
            a, b, c, d_source = grouped[:, :, group]
            d0 = np.left_shift(
                a, np.clip(ea - np.minimum(ea, eb), 0, 1)[:, None]
            ) - np.left_shift(b, np.clip(eb - np.minimum(ea, eb), 0, 1)[:, None])
            d1 = np.left_shift(
                c, np.clip(ec - np.minimum(ec, eb), 0, 1)[:, None]
            ) - np.left_shift(b, np.clip(eb - np.minimum(ec, eb), 0, 1)[:, None])
            five_source = np.stack((d0, d1, b))[:, use_five]
            five_weights = np.stack((u, v, u + v))
            issued += int(
                np.sum(
                    np.any(five_source != 0, axis=-1)
                    & np.any(five_weights != 0, axis=(1, 2))[:, None]
                )
            )
            tail = np.any(c != 0, axis=1).astype(int) + (
                np.any(d_source != 0, axis=1) & np.any(c != d_source, axis=1)
            )
            issued += int(tail[use_five].sum() + d[remaining & ~use_five].sum())
            needed = (transformed[:, :, group].sum(-1) != 0) & np.any(
                wo[:, 0] != 0, axis=-1
            )[:, None]
            selected_count = int(fast.sum())
            values = {
                "issued_partial_vectors": issued,
                "direct_reuse_partial_vectors": int(d.sum()),
                "strong_union_partial_vectors": int(baseline.sum()),
                "affine_selected_rows": int(selected.sum()),
                "ordinary_four_selected_rows": int(four.sum()),
                "integer_epilogue_rows": selected_count,
                "affine_correction_vector_updates": int(
                    np.sum(offsets[:, fast, group] != 0)
                ),
                "affine_weight_correction_vector_updates": int(needed[:, fast].sum()),
                "integer_core_conversion_values": 4 * selected_count * len(ids),
                "integer_output_conversion_values": 2 * selected_count * len(ids),
            }
            for key, value in values.items():
                result[key] += value
    return result


def audit_pair(codes, exponents, weights, weight_exponents, maps, rows, arrays, prefix):
    if len(rows) != 3 or {row["layout"] for row in rows} != {
        "canonical",
        "affine-first",
        "optimal-union",
    }:
        raise ValueError("complete unique layout records required")
    expected = direct_output(codes, exponents, weights, weight_exponents)
    for key in ("direct", "canonical", "affine-first", "optimal-union"):
        actual = arrays[prefix + key]
        if (
            actual.shape != expected.shape
            or actual.dtype != np.float32
            or actual.tobytes() != expected.tobytes()
        ):
            raise ValueError("independent ordered FP32 output differs: " + key)
    for layout, mapping in [("canonical", None), *maps.items()]:
        expected_work = work(codes, exponents, weights, mapping)
        row = next(row for row in rows if row["layout"] == layout)
        for key, value in expected_work.items():
            if row[key] != value:
                raise ValueError(
                    f"independent work mismatch {layout} {key}: {row[key]} != {value}"
                )
    return len(rows)
