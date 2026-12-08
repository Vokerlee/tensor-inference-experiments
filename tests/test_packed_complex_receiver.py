"""Independent four INT64 dots, recurrent Torch stores and full-domain inverse."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent46_receiver import _encode, prepare, replay
from complex_winograd import ORBITS, scheme


@pytest.mark.parametrize("guard", ["fixed-half", "sum-aware"])
@pytest.mark.parametrize(
    "layout", ["packed-column", "ordered-column", "ordered-column-rows"]
)
@pytest.mark.parametrize(
    "format,dtype",
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
@pytest.mark.parametrize("channels,outputs", [(32, 7), (257, 129)])
def test_native_packed_state_against_four_independent_wide_dots(
    guard, layout, format, dtype, channels, outputs
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels)
    x = (
        torch.from_numpy(rng.standard_normal((2, channels, 6, 6), dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    w = (
        torch.from_numpy(
            rng.standard_normal((outputs, channels, 3, 3), dtype=np.float32)
        )
        .bfloat16()
        .float()
        .numpy()
    )
    bias = (
        torch.from_numpy(rng.standard_normal(outputs, dtype=np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    p = prepare(w, bias, weight_guard=guard)
    result = replay(
        x, p, source_guard=guard, state_format=format, inverse_layout=layout
    )
    old = replay(x, p, source_guard=guard)
    assert result.source_statistics == old.source_statistics
    maps = scheme()
    source = (
        (maps.input @ torch.from_numpy(x).to(torch.complex64) @ maps.input.t())
        .permute(2, 3, 0, 1)
        .contiguous()
        .numpy()
    )
    full = np.zeros((6, 6, 2, outputs), np.complex64)
    values = {}
    for i, j, pair in ORBITS:
        parts = 1 if pair == (i, j) else 2
        values[i, j] = torch.zeros((parts, 2, outputs), dtype=dtype)
    for first in range(0, channels, 256):
        for i, j, pair in ORBITS:
            lhs, alpha, _ = _encode(
                source[i, j, :, first : first + 256], guard, pair == (i, j)
            )
            for panel in range(0, outputs, 128):
                rhs, beta = p.banks[first, panel, i, j]
                ar, br = lhs[0].astype(np.int64), rhs[0].astype(np.int64).T
                pr = ar @ br
                products = [pr]
                if len(lhs) != 1:
                    ai, bi = lhs[1].astype(np.int64), rhs[1].astype(np.int64).T
                    products = [pr - ai @ bi, ar @ bi + ai @ br]
                for component, product in enumerate(products):
                    value = product.astype(np.float32) * alpha[:, None]
                    value *= beta[None]
                    old_words = values[i, j][component, :, panel : panel + len(beta)]
                    old_words[:] = (old_words.float() + torch.from_numpy(value)).to(
                        dtype
                    )
    for i, j, pair in ORBITS:
        words = values[i, j].float().numpy()
        value = words[0].astype(np.complex64)
        if len(words) == 2:
            value += np.complex64(1j) * words[1]
        full[i, j] = value
        full[pair] = value.conj()
    full = full.transpose(2, 3, 0, 1).astype(np.complex128)
    a = scheme(dtype=torch.complex128).output.numpy()
    expected = (a @ full @ a.T).real + bias[None, :, None, None]
    magnitude = abs(a) @ abs(full) @ abs(a.T) + abs(bias[None, :, None, None])
    assert np.all(
        abs(result.output - expected) <= 64 * np.finfo(np.float32).eps * magnitude
    )
    for field in (
        "issued_vectors",
        "fixed_return_vectors",
        "valid_macs",
        "valid_lhs_bytes",
        "programmed_weight_payload_bytes",
        "current_range_values",
        "policy_matrix_products",
        "integer_recombine_scalar_additions",
    ):
        assert result.work[field] == old.work[field]
    work = result.work
    groups = (channels + 255) // 256
    width = 4 if format == "fp32" else 2
    assert work["coordinate_state_write_bytes"] == groups * 36 * 2 * outputs * width
    assert (
        work["coordinate_state_read_bytes"] == (groups + 1) * 36 * 2 * outputs * width
    )
    assert work["coordinate_state_initialization_bytes"] == 36 * 2 * outputs * width
    assert work["scalar_scale_multiplies"] == 72 * groups * 2 * outputs
    assert work["packed_inverse_scalar_additions"] == 140 * 2 * outputs
    factor = (
        {"fp32": 308, "fp16": 236, "bf16": 240}
        if layout == "packed-column"
        else {"fp32": 148, "fp16": 124, "bf16": 128}
    )[format]
    expected_peak = factor * 2 * min(128, outputs)
    if layout == "ordered-column-rows":
        expected_peak -= 32 * min(128, outputs)
    assert work["peak_internal_result_workspace_bytes"] == expected_peak
    assert (
        work["peak_complex_coordinate_bytes"] == work["peak_complex_spatial_bytes"] == 0
    )


def test_zero_state_and_unsupported_layouts():
    x = np.zeros((1, 32, 6, 6), np.float32)
    p = prepare(np.zeros((7, 32, 3, 3), np.float32))
    for format in ("fp32", "fp16", "bf16"):
        result = replay(x, p, state_format=format, inverse_layout="packed-column")
        np.testing.assert_array_equal(result.output, 0)
        assert result.work["issued_vectors"] == 0
        assert result.work["coordinate_state_write_bytes"] > 0
    for options in (
        dict(state_format="fp16"),
        dict(inverse_layout="packed"),
        dict(state_format="int16", inverse_layout="packed-column"),
    ):
        with pytest.raises(ValueError):
            replay(x, p, **options)
