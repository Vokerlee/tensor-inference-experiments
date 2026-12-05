"""Independent live-block clipping scores, decisions, work and output checks.

No live-score producer, source encoder, normalizer or product executor is
imported. Reuses earlier independent source alignment and output audit helpers.
"""

import numpy as np

from array_evidence_audit import array_identity
from audit_winograd_precision_control import transform, verify_metric
from one_sided_post_audit import encode_limit, expected_work
from producer_exact_audit import inverse, normalize, pixel_codes, prepare_encoded


OFFSETS = (0, -1, -2, 1)
POLICIES = (
    "absmax",
    "fixed-half",
    "fixed-quarter",
    "source-sse",
    "weight-diagonal-sse",
)


def reduce_channels(values):
    current = np.moveaxis(values, 2, -1)
    while current.shape[-1] > 1:
        current = current.reshape(*current.shape[:-1], -1, 2).sum(-1, dtype=np.float32)
    return current[..., 0]


def score_table(patches, weights):
    _, base = pixel_codes(patches)
    diagonal = np.empty(patches.shape[1], np.float32)
    for channel in range(len(diagonal)):
        flat = weights[:, channel].astype(np.float64).ravel()
        diagonal[channel] = np.dot(flat, flat)
    values = np.pad(patches, ((0, 0), (0, (-patches.shape[1]) % 128), (0, 0), (0, 0)))
    values = values.reshape(len(patches), -1, 128, 6, 6)
    h = np.pad(diagonal, (0, (-len(diagonal)) % 128)).reshape(1, -1, 128, 1, 1)
    plain, weighted, valid, codes, rounded = [], [], [], [], []
    for offset in OFFSETS:
        step = np.ldexp(np.ones(base.shape, np.float32), base + offset)
        with np.errstate(
            over="ignore", invalid="ignore", under="ignore", divide="ignore"
        ):
            ratio = np.divide(values, step[:, :, None], dtype=np.float32)
            rounding = np.rint(ratio)
            q = np.clip(rounding, -127, 127).astype(np.int8)
            reconstructed = q.astype(np.float32) * step[:, :, None]
            squared = np.square(reconstructed - values)
            sse = reduce_channels(squared)
            wse = reduce_channels(squared * h)
        supported = (
            (step > 0)
            & np.isfinite(step)
            & np.isfinite(reconstructed).all(2)
            & np.isfinite(sse)
            & np.isfinite(wse)
        )
        plain.append(np.where(supported, sse, np.float32(np.inf)))
        weighted.append(np.where(supported, wse, np.float32(np.inf)))
        valid.append(supported)
        codes.append(q)
        rounded.append(rounding)
    return (
        values,
        base,
        diagonal,
        np.stack(plain),
        np.stack(weighted),
        np.stack(valid),
        codes,
        rounded,
    )


def selection_statistics(
    policy,
    values,
    base,
    choice,
    codes,
    exponent,
    rounding,
    plain,
    weighted,
    valid,
    channels,
):
    offsets = np.asarray(OFFSETS, np.int32)[choice]
    score = np.take_along_axis(plain, choice[None], 0)[0]
    wscore = np.take_along_axis(weighted, choice[None], 0)[0]
    scored = policy in POLICIES[3:]
    return dict(
        policy=policy,
        producer_codes=array_identity(codes),
        producer_exponents=array_identity(exponent),
        selected_offset_histogram={
            str(offset): int((offsets == offset).sum()) for offset in OFFSETS
        },
        code_saturation_values=int((np.abs(rounding) > 127).sum()),
        source_score_sum_fp64=float(score.astype(np.float64).sum()),
        diagonal_score_sum_fp64=float(wscore.astype(np.float64).sum()),
        code_values=values.size,
        cell_count=choice.size,
        unsupported_candidate_cells=int((~valid).sum()),
        logical_candidate_encodings=values.size * (3 if scored else 1),
        logical_score_squares=values.size * 3 if scored else 0,
        logical_weight_multiplications=(
            values.size * 3 if policy == "weight-diagonal-sse" else 0
        ),
        logical_tree_adds=choice.size * 127 * 3 if scored else 0,
        prepared_channel_metadata_bytes=(
            channels * 4 if policy == "weight-diagonal-sse" else 0
        ),
        raw_fp32_bytes_per_staged_cell=512,
        score_contract="FP32 squared residual and balanced128 adjacent-pair tree; prepared FP32 channel energies",
    )


def check_operator(patches, weights, bias, reference, operator, saved):
    values, base, diagonal, plain, weighted, valid, options, rounded = score_table(
        patches, weights
    )
    for key, actual in (
        ("base_exponents", base),
        ("weight_diagonal", diagonal),
        ("source_scores", plain),
        ("diagonal_scores", weighted),
        ("candidate_valid", valid),
    ):
        np.testing.assert_array_equal(saved[key], actual)
    comparable = valid[0] & valid[3]
    assert (plain[0][comparable] <= plain[3][comparable]).all() and (
        weighted[0][comparable] <= weighted[3][comparable]
    ).all()
    _, kernel = transform(patches, weights)
    integers = output_values = 0
    assert [c["policy"] for c in operator["cases"]] == list(POLICIES)
    for case in operator["cases"]:
        policy = case["policy"]
        if policy in POLICIES[:3]:
            choice = np.full(base.shape, POLICIES.index(policy), np.uint8)
        else:
            choice = (
                (plain if policy == "source-sse" else weighted)[:3]
                .argmin(0)
                .astype(np.uint8)
            )
        np.testing.assert_array_equal(saved[policy + "-choices"], choice)
        exponent = base + np.asarray(OFFSETS, np.int32)[choice]
        selected_codes = np.zeros(values.shape, np.int8)
        selected_rounding = np.zeros(values.shape, np.float32)
        for index in range(4):
            mask = (choice == index)[:, :, None]
            selected_codes = np.where(mask, options[index], selected_codes)
            selected_rounding = np.where(mask, rounded[index], selected_rounding)
        code = selected_codes.reshape(len(patches), -1, 6, 6)
        expected_selection = selection_statistics(
            policy,
            values,
            base,
            choice,
            code,
            exponent,
            selected_rounding,
            plain,
            weighted,
            valid,
            patches.shape[1],
        )
        assert case["selection"] == expected_selection
        _, _, _, _, planes, refs, _, stats = prepare_encoded(patches, code, exponent)
        source = case["source"]
        assert all(source[k] == v for k, v in stats.items())
        assert source["producer_codes"] == array_identity(code) and source[
            "producer_exponents"
        ] == array_identity(exponent)
        assert source["transformed_code_identity"] == array_identity(planes) and source[
            "common_exponent_identity"
        ] == array_identity(refs)
        assert (
            source["source_window_live_values"]
            == 4 * len(patches) * patches.shape[1] * 16
            and source["headroom_bits"] == 6
        )
        expanded = np.broadcast_to(refs[None], (16, *refs.shape))
        normalized, exponents, trim = normalize(planes, expanded)
        assert trim == case["trim"]
        accumulated = None
        assert len(case["groups"]) == (weights.shape[1] + 255) // 256
        for group, first in enumerate(range(0, weights.shape[1], 256)):
            stop = min(first + 256, weights.shape[1])
            lhs = normalized[:, :, first:stop]
            right, steps = encode_limit(kernel[:, first:stop].transpose(0, 2, 1), 127)
            rhs = right.transpose(0, 2, 1)
            wide = lhs.astype(np.float64) @ rhs.astype(np.float64)
            assert (
                np.equal(wide, np.rint(wide)).all()
                and np.abs(wide).max(initial=0) < 2**31
            )
            integer = wide.astype(np.int32)
            exp = exponents[:, :, group]
            record = dict(
                channel_start=first,
                source_codes=array_identity(lhs),
                source_exponents=array_identity(exp),
                weight_codes=array_identity(rhs),
                weight_steps=array_identity(steps),
                integer_output_identity=array_identity(integer),
                **expected_work(lhs, rhs)
            )
            assert record == case["groups"][group]
            partial = (
                np.ldexp(integer.astype(np.float32), exp[:, :, None])
                * steps[:, None, :]
            )
            accumulated = partial if accumulated is None else accumulated + partial
            integers += integer.size
        output = inverse(accumulated, bias)
        assert case["output_identity"] == array_identity(output)
        verify_metric(
            output,
            reference,
            case,
            {policy + "_region_squared_error": saved[policy + "-region-error-squared"]},
        )
        output_values += output.size
    return integers, output_values, valid.size
