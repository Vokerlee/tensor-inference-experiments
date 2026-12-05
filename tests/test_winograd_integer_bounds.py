from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_affine_winograd import A, B, ENDPOINT_FACTORS, H
from winograd_integer_bounds import INT32_MAX, inverse_prefix_bounds, stage_bounds


def test_shared_variables_give_tighter_inverse_subset_bounds():
    assert {k: v["coefficient_l1"] for k, v in inverse_prefix_bounds().items()} == dict(
        vertical=48, horizontal=48
    )
    assert stage_bounds(127, 127, 256)["inverse_subset_sum_bound"] == 198193152


@pytest.mark.parametrize(
    "source_bits,weight_bits,safe",
    [
        (11, 8, True),
        (8, 11, True),
        (10, 9, True),
        (9, 10, True),
        (10, 10, False),
        (12, 8, False),
        (14, 14, False),
    ],
)
def test_precision_pairs_are_checked_per_stage(source_bits, weight_bits, safe):
    result = stage_bounds(2 ** (source_bits - 1) - 1, 2 ** (weight_bits - 1) - 1, 256)
    assert result["signed_int32_stage_bound_sufficient"] is safe
    if source_bits == weight_bits == 14:
        assert not result["two_symmetric_int8_digits_sufficient"]


@pytest.mark.parametrize(
    "source_limit,weight_limit", [(1023, 127), (127, 1023), (511, 255), (255, 511)]
)
def test_actual_two_digit_reconstruction_and_every_inverse_subset(
    source_limit, weight_limit
):
    rng = np.random.default_rng(source_limit)
    source = rng.choice([-source_limit, source_limit], (3, 256, 4, 4)).astype(np.int64)
    weight = rng.choice([-weight_limit, weight_limit], (3, 256, 3, 3)).astype(np.int64)
    x = B @ source @ B.T
    w = H @ weight @ H.T
    x = x.transpose(2, 3, 0, 1).reshape(16, 3, 256)
    w = w.transpose(2, 3, 1, 0).reshape(16, 256, 3)
    assert not np.any(w % ENDPOINT_FACTORS[:, None, None])
    factored = w // ENDPOINT_FACTORS[:, None, None]

    def digits(values):
        high = np.where(np.abs(values) > 127, (values + 64) // 128, 0)
        low = values - 128 * high
        assert max(np.abs(low).max(), np.abs(high).max()) <= 127
        return low, high

    result = np.zeros((16, 3, 3), np.int64)
    for i, lhs in enumerate(digits(x)):
        for j, rhs in enumerate(digits(factored)):
            term = (lhs @ rhs) * 128 ** (i + j)
            assert np.abs(term).max() <= INT32_MAX
            result += term
            assert np.abs(result).max() <= INT32_MAX
    result *= ENDPOINT_FACTORS[:, None, None]
    np.testing.assert_array_equal(result, x @ w)
    planes = result.reshape(4, 4, 3, 3).transpose(2, 3, 0, 1)
    bounds = stage_bounds(source_limit, weight_limit, 256)
    vertical = A @ planes
    for y in range(2):
        live = list(np.flatnonzero(A[y]))
        for mask in range(1 << len(live)):
            subset = [i for bit, i in enumerate(live) if mask & (1 << bit)]
            first = sum(
                (A[y, i] * planes[:, :, i] for i in subset),
                start=np.zeros((3, 3, 4), np.int64),
            )
            second = sum(
                (A[y, i] * vertical[:, :, :, i] for i in subset),
                start=np.zeros((3, 3, 2), np.int64),
            )
            assert np.abs(first).max() <= bounds["inverse_subset_sum_bound"]
            assert np.abs(second).max() <= bounds["inverse_subset_sum_bound"]
    output = vertical @ A.T
    direct = np.empty((3, 3, 2, 2), np.int64)
    for y in range(2):
        for xcoord in range(2):
            direct[:, :, y, xcoord] = np.einsum(
                "mcij,ncij->mn", source[:, :, y : y + 3, xcoord : xcoord + 3], weight
            )
    np.testing.assert_array_equal(output, 4 * direct)


@pytest.mark.parametrize(
    "arguments", [(0, 127, 256), (127, 127, 257), (True, 127, 128)]
)
def test_unsupported_domains_are_rejected(arguments):
    with pytest.raises(ValueError):
        stage_bounds(*arguments)
