"""Independent full-domain inverse and global-conjugacy packing controls."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from complex_winograd import ORBITS, conjugate_index, scheme
from coordinate_state import CoordinateState
from packed_complex_inverse import LAYOUT, inverse


def expand(words):
    result = np.empty((6, 6, *words.shape[1:]), np.complex128)
    plane = 0
    for i, j, pair in ORBITS:
        value = words[plane].astype(np.complex128)
        plane += 1
        if pair != (i, j):
            value += 1j * words[plane].astype(np.float64)
            plane += 1
        result[i, j] = value
        result[pair] = value.conj()
    assert plane == 36
    return result


@pytest.mark.parametrize("plane", range(36))
def test_each_independent_real_basis_matches_full_complex_inverse(plane):
    state = CoordinateState(36, 1, 1, "fp32")
    state.words[plane] = 1
    full = expand(state.words).transpose(2, 3, 0, 1)
    a = scheme(dtype=torch.complex128).output.numpy()
    expected = a @ full @ a.T
    actual, work = inverse(state)
    np.testing.assert_array_equal(expected.imag, 0)
    np.testing.assert_array_equal(actual, expected.real)
    assert state.work["coordinate_state_read_bytes"] == state.words.nbytes
    assert work["packed_inverse_scalar_additions"] == 140
    assert work["peak_internal_result_workspace_bytes"] == 308


@pytest.mark.parametrize(
    "format,dtype",
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
def test_recurrently_rounded_state_and_memory_inventory(format, dtype):
    rng = np.random.default_rng(42)
    state = CoordinateState(36, 3, 7, format)
    independent = torch.zeros((36, 3, 7), dtype=dtype)
    for _ in range(3):
        for plane in range(36):
            value = rng.uniform(-20, 20, (3, 7)).astype(np.float32)
            state.add(plane, value)
            independent[plane] = (
                independent[plane].float() + torch.from_numpy(value)
            ).to(dtype)
    words = independent.float().numpy()
    full = expand(words).transpose(2, 3, 0, 1)
    a = scheme(dtype=torch.complex128).output.numpy()
    expected = a @ full @ a.T
    result, work = inverse(state)
    # Absolute condition bound, not a relative tolerance around near-zero outputs.
    magnitude = abs(a) @ abs(full) @ abs(a.T)
    assert np.all(
        abs(result - expected.real) <= 64 * np.finfo(np.float32).eps * magnitude
    )
    assert np.max(abs(expected.imag)) < 1e-12
    factor = {"fp32": 308, "fp16": 236, "bf16": 240}[format]
    assert work["peak_internal_result_workspace_bytes"] == factor * 3 * 7
    assert work["peak_inverse_vertical_bytes"] == 96 * 3 * 7
    assert work["peak_inverse_column_bytes"] == 48 * 3 * 7
    assert state.work["coordinate_state_read_bytes"] == 4 * state.words.nbytes
    assert state.work["coordinate_state_write_bytes"] == 3 * state.words.nbytes


def test_global_conjugacy_does_not_imply_row_conjugacy_in_complex_column():
    state = CoordinateState(36, 1, 1, "fp32")
    state.words[:] = np.arange(36, dtype=np.float32)[:, None, None]
    full = expand(state.words)
    assert full[4, 3] != full[3, 3].conj()
    for i in range(6):
        for j in range(6):
            np.testing.assert_array_equal(
                full[conjugate_index(i), conjugate_index(j)], full[i, j].conj()
            )
            real, imag, sign = LAYOUT[i, j]
            expected = state.words[real].astype(np.complex128)
            if imag is not None:
                expected += 1j * sign * state.words[imag]
            np.testing.assert_array_equal(full[i, j], expected)
    with pytest.raises(ValueError):
        inverse(CoordinateState(49, 1, 1, "fp32"))
