"""Affine commutation, physical tails, row elision and wrapper restoration."""

from pathlib import Path
import sys

import numpy as np
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_precision_torch import changed_linears, spatial_linear
from cpu_int8_matrix import prepare_weights
from audit_spatial_precision_vision import verify_call, verify_integer_inventory


@pytest.mark.parametrize("bits", (5, 7))
@torch.inference_mode()
def test_odd_bit_direct_control_matches_independent_grouped_integer_oracle(bits):
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(1, 3, 5, 384)).astype(np.float32)
    raw[0, 0, 0] = 0
    wc = rng.integers(-127, 128, (96, 2, 256), dtype=np.int16).astype(np.int8)
    wc[:, 1, 128:] = 0
    steps = rng.uniform(0.001, 0.01, (96, 2)).astype(np.float32)
    integer = prepare_weights(wc, steps)
    weight = torch.from_numpy((wc * steps[..., None]).reshape(96, -1)[:, :384].copy())
    bias = torch.arange(96, dtype=torch.float32) / 32
    output, record, trace = spatial_linear(
        torch.from_numpy(raw), weight, bias, f"pot{bits}", integer_weight=integer
    )
    # Independent containment and floor/remainder RNE; no producer quantizer.
    grouped = np.pad(raw.reshape(15, 384), ((0, 0), (0, 128))).reshape(15, 2, 256)
    limit = (1 << (bits - 1)) - 1
    maximum = np.max(np.abs(grouped.astype(np.float64)), axis=-1)
    exponent = np.ceil(np.log2(np.maximum(maximum, 1e-100) / limit)).astype(np.int32)
    exponent[maximum == 0] = 0
    scaled = np.ldexp(grouped.astype(np.float64), -exponent[..., None])
    lower = np.floor(scaled)
    fraction = scaled - lower
    codes = lower + ((fraction > 0.5) | ((fraction == 0.5) & (lower % 2 == 1)))
    expected = np.zeros((15, 96), np.float32)
    for group in range(2):
        dot = codes[:, group].astype(np.int64) @ wc[:, group].astype(np.int64).T
        weighted = np.multiply(
            dot.astype(np.float32), steps[:, group], dtype=np.float32
        )
        partial = np.ldexp(weighted, exponent[:, group, None])
        expected = np.add(expected, partial, dtype=np.float32)
    expected = np.add(expected, bias.numpy(), dtype=np.float32)
    assert output.numpy().tobytes() == expected.reshape(1, 3, 5, 96).tobytes()
    assert record["retained_rows"] == record["dense_rows"] == 15
    assert record["logical_code_bytes"] == 15 * 384 * bits // 8
    assert record["integer_square_values"] == record["source_order_comparators"] == 0
    call = dict(record, trace_prefix="c")
    arrays = {f"c-{key}": value for key, value in trace.items()}
    verify_call(call, arrays, f"pot{bits}", 4)
    verify_integer_inventory(call, arrays, f"pot{bits}", 4, False)
    arrays["c-widths"][0] = 4
    with pytest.raises(AssertionError):
        verify_call(call, arrays, f"pot{bits}", 4)


@pytest.mark.parametrize("case", ("auto-t4", "energy-t6"))
@torch.inference_mode()
def test_constant_source_row_elision_preserves_bias_and_integer_affine_values(case):
    value = torch.ones(1, 8, 8, 384)
    weight = torch.arange(96 * 384, dtype=torch.float32).reshape(96, 384) % 15 - 7
    bias = torch.arange(96, dtype=torch.float32)
    output, record, _ = spatial_linear(value, weight, bias, case, size=8)
    torch.testing.assert_close(
        output, torch.nn.functional.linear(value, weight, bias), rtol=0, atol=0
    )
    assert record["retained_rows"] == 1 and record["dense_rows"] == 64
    assert record["retained_k256_n128_products"] == 512 * 128
    assert record["valid_final_fp32_bytes"] == 64 * 96 * 4


@torch.inference_mode()
def test_raw_basis_affine_control_and_odd_edges_use_every_real_row():
    generator = torch.Generator().manual_seed(7)
    value = torch.randint(-7, 8, (1, 7, 9, 96), generator=generator).float()
    weight = torch.randint(-7, 8, (192, 96), generator=generator).float()
    bias = torch.arange(192, dtype=torch.float32)
    output, record, _ = spatial_linear(value, weight, bias, "basis-raw", size=4)
    torch.testing.assert_close(
        output, torch.nn.functional.linear(value, weight, bias), rtol=0, atol=0
    )
    assert record["direct_edge_rows"] == 31
    assert record["retained_rows"] == 63
    assert record["dense_k256_n128_products"] == 63 * 256 * 256


@torch.inference_mode()
def test_context_restores_forward_after_failure_and_non_native_weights_are_explicit():
    layer = torch.nn.Linear(96, 128)
    original = layer.forward
    records, arrays = [], {}
    try:
        with changed_linears(
            {"layer": layer},
            {"layer": torch.zeros_like(layer.weight)},
            "weights8",
            records,
            arrays,
        ):
            result = layer(torch.ones(1, 2, 2, 96))
            torch.testing.assert_close(
                result, layer.bias.expand(1, 2, 2, 128), rtol=0, atol=0
            )
            raise RuntimeError("test restoration")
    except RuntimeError:
        pass
    assert layer.forward == original
    assert len(records) == 1 and arrays["call0000-widths"].shape == (4,)


@pytest.mark.parametrize(
    "drop_order,allocator",
    (
        ("fixed", "admission"),
        ("ascending", "admission"),
        ("leading-bit", "admission"),
        ("fixed", "joint"),
    ),
)
@torch.inference_mode()
def test_integer_folded_pair_matches_at_real_odd_edges_and_k_n_tails(
    drop_order, allocator
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    codes = rng.integers(-127, 128, (96, 2, 256), dtype=np.int16).astype(np.int8)
    codes[:, 1, 128:] = 0
    steps = rng.uniform(0.001, 0.01, (96, 2)).astype(np.float32)
    integer = prepare_weights(codes, steps)
    weight = torch.from_numpy(
        (codes.astype(np.float32) * steps[..., None]).reshape(96, -1)[:, :384].copy()
    )
    source = torch.from_numpy(rng.normal(size=(1, 7, 9, 384)).astype(np.float32))
    bias = torch.arange(96, dtype=torch.float32) / 32
    normal, record, trace = spatial_linear(
        source,
        weight,
        bias,
        "energy-t4",
        integer_weight=integer,
        drop_order=drop_order,
        energy_allocator=allocator,
    )
    folded, other, other_trace = spatial_linear(
        source,
        weight,
        bias,
        "energy-t4",
        integer_weight=integer,
        fold_normalization=True,
        drop_order=drop_order,
        energy_allocator=allocator,
    )
    assert normal.numpy().tobytes() == folded.numpy().tobytes()
    for key in trace:
        np.testing.assert_array_equal(trace[key], other_trace[key])
    assert record["direct_edge_rows"] == 31
    assert (
        record["compiled_inverse_halves"] > 0 and other["compiled_inverse_halves"] == 0
    )
    assert record["reference_integer_dots"] == other["reference_integer_dots"] > 0
    assert record["source_order_comparators"] == (126 if drop_order != "fixed" else 0)
    assert record["source_drop_admissions"] == (0 if allocator == "joint" else 30)
    if allocator == "joint":
        assert (
            record["source_price_evaluations"] > 0
            and record["source_boundary_admissions"] == 30
        )


@pytest.mark.parametrize("allocator", ("admission", "joint"))
@torch.inference_mode()
def test_integer_identity_all_zero_blocks_need_no_products(allocator):
    codes = np.ones((96, 2, 256), np.int8)
    weights = prepare_weights(codes, np.ones((96, 2), np.float32))
    bias = torch.arange(96, dtype=torch.float32)
    output, record, _ = spatial_linear(
        torch.zeros(1, 4, 4, 384),
        torch.zeros(96, 384),
        bias,
        "identity-energy-t4",
        integer_weight=weights,
        energy_allocator=allocator,
    )
    torch.testing.assert_close(output, bias.expand(1, 4, 4, 96), rtol=0, atol=0)
    assert record["retained_rows"] == record["reference_integer_dots"] == 0
