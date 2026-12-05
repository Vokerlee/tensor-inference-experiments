"""Independent digit counts and integer-output witnesses for the common driver.

No producer transform, digit splitter or selector is imported. Frozen native
inputs and independent quantizer replay are supplied by the affine audit driver.
"""

import numpy as np


def centered(values, axis, mode):
    low, high = values.min(axis), values.max(axis)
    needs = (low < -127) | (high > 127)
    if mode == "none":
        needs[:] = False
    elif mode == "dc":
        needs[np.arange(16) != 5] = False
    offset = np.where(needs, (low + high) // 2, 0)
    return values - np.expand_dims(offset, axis), offset


def digits(values):
    quotient, remainder = np.divmod(values + 64, 128)
    wide = (values < -127) | (values > 127)
    return np.where(wide, remainder - 64, values), np.where(wide, quotient, 0)


def replay_digits(source, weights, rows, saved, tag):
    input_matrix = np.array(
        [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int64
    )
    output_matrix = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.int64)
    tiles = (
        np.stack(
            [
                source[:, :, y : y + 4, x : x + 4]
                for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))
            ],
            1,
        )
        .reshape(-1, source.shape[1], 4, 4)
        .astype(np.int64)
    )
    wt = weights.astype(np.int64)
    m, c = tiles.shape[:2]
    n = len(wt)
    panels = (n + 127) // 128
    raw_left = (
        (input_matrix @ tiles @ input_matrix.T).transpose(2, 3, 0, 1).reshape(16, m, c)
    )
    direct = np.zeros(m, np.int64)
    for y in range(2):
        for x in range(2):
            taps = (
                tiles[:, :, y : y + 3, x : x + 3].transpose(0, 2, 3, 1).reshape(m, -1)
            )
            taps = np.pad(taps, ((0, 0), (0, -taps.shape[-1] % 256)))
            direct += np.any(taps.reshape(m, -1, 256) != 0, -1).sum(-1)
    np.testing.assert_array_equal(saved[tag + "direct_vectors"], direct)
    conclusions = []
    for row in rows:
        factored = row["factored_endpoints"]
        sm = row["source_mode"]
        wm = row["weight_mode"]
        kernel = np.array([[1, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 1]], np.int64)
        if not factored:
            kernel[[0, 3]] *= 2
        raw_right = (kernel @ wt @ kernel.T).transpose(2, 3, 1, 0).reshape(16, c, n)
        left, lo = centered(raw_left, 2, sm)
        right, ro = centered(raw_right, 1, wm)
        lhs = digits(left)
        rhs = digits(right)
        source_presence = np.stack([np.any(x, axis=2) for x in lhs], -1)
        weight_presence = np.stack(
            [
                np.stack(
                    [
                        np.any(x[:, :, p : p + 128], axis=(1, 2))
                        for p in range(0, n, 128)
                    ],
                    -1,
                )
                for x in rhs
            ],
            -1,
        )
        individual = []
        for i in range(2):
            for j in range(2):
                individual.append(
                    (
                        source_presence[:, :, i, None].astype(np.int64)
                        * weight_presence[:, None, :, j]
                    ).sum(0)
                )
        counts = sum(individual)
        selected = counts < direct[:, None]
        name = tag + f"{int(factored)}-{sm}-{wm}-"
        for label, value in [
            ("source_digit_presence", source_presence),
            ("weight_digit_presence", weight_presence),
            ("candidate_vectors", counts),
            ("selected", selected),
        ]:
            np.testing.assert_array_equal(saved[name + label], value)
        first = second = 0
        for panel in range(panels):
            use = selected[:, panel]
            columns = slice(128 * panel, min(n, 128 * (panel + 1)))
            first += int(
                (
                    (lo[:, use, None] != 0)
                    & (raw_right[:, :, columns].sum(1)[:, None] != 0)
                ).sum()
            )
            second += int(
                (
                    (left[:, use].sum(-1)[..., None] != 0) & (ro[:, None, columns] != 0)
                ).sum()
            )
        baseline = int(direct.sum() * panels)
        saving = int(np.sum((direct[:, None] - counts) * selected))
        expected = dict(
            direct_vectors=baseline,
            selected_core_and_fallback_vectors=baseline - saving,
            saved_vectors=saving,
            selected_tile_panels=int(selected.sum()),
            candidate_vector_total_if_forced=int(counts.sum()),
            low_low_low_high_high_low_high_high_selected_vectors=[
                int(np.sum(v * selected)) for v in individual
            ],
            source_offset_multiplications=first,
            weight_offset_multiplications=second,
            source_high_digit_nonzero_values=int(np.count_nonzero(lhs[1])),
            weight_high_digit_nonzero_values=int(np.count_nonzero(rhs[1])),
            source_integer_values=int(left.size),
            weight_integer_values=int(right.size),
            live_channels=c,
            output_columns=n,
            all_prepared_nonzero_weight_digit_bank_payload_bytes=int(
                weight_presence.sum()
            )
            * 256
            * 128,
            weight_sum_payload_bytes=16 * n * 4,
            weight_offset_payload_bytes=16 * n * 2 if wm == "planes" else 0,
        )
        for key, value in expected.items():
            if row[key] != value:
                raise ValueError(f"{key}: {row[key]} != {value}")
        witnesses = 0
        for panel in np.flatnonzero(selected.any(0))[:1]:
            i = int(np.flatnonzero(selected[:, panel])[0])
            columns = np.arange(128 * panel, min(n, 128 * panel + 2))
            products = np.zeros((16, len(columns)), np.int64)
            for x in range(2):
                for y in range(2):
                    products += 128 ** (x + y) * np.einsum(
                        "pk,pkn->pn", lhs[x][:, i], rhs[y][:, :, columns]
                    )
            np.testing.assert_array_equal(
                products, np.einsum("pk,pkn->pn", left[:, i], right[:, :, columns])
            )
            products += (
                lo[:, i, None] * raw_right[:, :, columns].sum(1)
                + left[:, i].sum(-1)[:, None] * ro[:, columns]
            )
            if factored:
                products *= np.outer([2, 1, 1, 2], [2, 1, 1, 2]).reshape(16, 1)
            numerator = (
                output_matrix @ products.T.reshape(len(columns), 4, 4) @ output_matrix.T
            )
            direct_result = np.empty((len(columns), 2, 2), np.int64)
            for y in range(2):
                for x in range(2):
                    direct_result[:, y, x] = (
                        wt[columns] * tiles[i, :, y : y + 3, x : x + 3]
                    ).sum((1, 2, 3))
            np.testing.assert_array_equal(numerator, 4 * direct_result)
            witnesses = len(columns)
        affine_legal = (~source_presence[:, :, 1].any(0))[:, None] & (
            ~weight_presence[:, :, 1].any(0)
        )[None]
        affine_saving = int(
            np.maximum(
                np.where(affine_legal, direct[:, None] - individual[0], 0), 0
            ).sum()
        )
        conclusions.append(
            dict(
                passed=True,
                group=row["group"],
                factored_endpoints=factored,
                source_mode=sm,
                weight_mode=wm,
                direct_vectors=baseline,
                saved_vectors=saving,
                affine_only_saved_vectors=affine_saving,
                integer_output_witness_columns=witnesses,
            )
        )
    return conclusions
