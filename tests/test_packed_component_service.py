"""Finite mixed physical forms retain logical planes, zeros and typed words."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_update_service import Contract, packets, simulate


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("queue", [1, 4, 32])
@pytest.mark.parametrize("sign", [-1, 1])
def test_direct_components_keep_dense_updates_and_pay_every_return(format, queue, sign):
    groups = tuple((((True, False),), ((True, False), (True, False))) for _ in range(3))
    result = simulate(
        groups,
        7,
        format,
        Contract(queue_packets=queue),
        trace=True,
        product_layout="packed-components-v1",
        karatsuba_sign=sign,
    )
    assert result["planes"] == 3
    assert result["logical_packet_opportunities"] == 18
    assert result["array_vectors"] == 9
    assert result["fixed_fp32_return_bytes"] == 9 * 512
    assert (
        result["prefix_arena_bytes"]
        == result["prefix_read_bytes"]
        == result["prefix_write_bytes"]
        == 0
    )
    assert result["packed_mode_descriptor_bytes"] == 64
    assert result["update_arithmetic_vector_operations"] == 54
    assert result["update_conversion_vector_operations"] == 36 * (format != "fp32")
    assert (
        result["state_update_read_bytes"]
        == result["state_update_write_bytes"]
        == 18 * 7 * (4 if format == "fp32" else 2)
    )
    assert (
        result["fifo_raw_bytes"]
        == result["inflight_state_register_bytes"]
        == queue * 512
    )
    assert result["peak_queue_packets"] <= queue
    assert result["work"]["synthetic-zero-packets"] == 9


def fixture(sign):
    rng = np.random.default_rng(20261208)
    rows, outputs = 3, 5
    geometry = ((1, 2, 3), (1, 3, 2), (1, 2, 2))
    support, products, terms = [], [], []
    for physical in geometry:
        group_support, group_products, group_terms = [], [], []
        for pieces in physical:
            ar = rng.integers(-4, 5, (rows, 3), dtype=np.int32)
            ai = rng.integers(-4, 5, (rows, 3), dtype=np.int32)
            ar[1] = ai[1] = 0  # Synthetic zeros must still retire typed cells.
            wr = rng.integers(-4, 5, (3, outputs), dtype=np.int32)
            wi = rng.integers(-4, 5, (3, outputs), dtype=np.int32)
            real = ar @ wr - ai @ wi
            imag = ar @ wi + ai @ wr
            if pieces == 1:
                dots, target, lhs = [ar @ wr], [ar @ wr], [ar]
            elif pieces == 2:
                dots, target, lhs = (
                    [real, imag],
                    [real, imag],
                    [np.concatenate((ar, ai), axis=1)] * 2,
                )
            else:
                dots = [ar @ wr, ai @ wi, (ar + sign * ai) @ (wr + sign * wi)]
                target, lhs = [real, imag], [ar, ai, ar + sign * ai]
            group_support.append(
                tuple(tuple(bool(v) for v in np.any(x, axis=1)) for x in lhs)
            )
            group_products.append(dots)
            group_terms.append(target)
        support.append(tuple(group_support))
        products.append(group_products)
        terms.append(group_terms)
    return tuple(support), products, terms


@pytest.mark.parametrize(
    "format,dtype",
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("initialization", ["explicit-zero", "first-write"])
@pytest.mark.parametrize("conversion", [None, 1])
def test_mixed_k_direct_and_signed_karatsuba_preserve_serial_words(
    format, dtype, sign, initialization, conversion
):
    support, products, terms = fixture(sign)
    rng = np.random.default_rng(42)
    alpha = rng.uniform(1e-4, 0.1, (3, 3, 3)).astype(np.float32)
    beta = rng.uniform(1e-4, 0.1, (3, 3, 5)).astype(np.float32)
    alpha[:, :, 2] = 1e-12
    expected = torch.zeros((5, 3, 5), dtype=dtype)
    for g, group in enumerate(terms):
        plane = 0
        for orbit, components in enumerate(group):
            for component, integer in enumerate(components):
                value = integer.astype(np.float32) * alpha[g, orbit, :, None]
                value *= beta[g, orbit, None, :]
                expected[plane + component] = (
                    expected[plane + component].float() + torch.from_numpy(value)
                ).to(dtype)
            plane += len(components)
    result = simulate(
        support,
        5,
        format,
        Contract(arithmetic_vectors=2, conversion_vectors=conversion, queue_packets=8),
        trace=True,
        initialization=initialization,
        product_layout="packed-components-v1",
        karatsuba_sign=sign,
    )
    state = (
        torch.full_like(expected, float("nan"))
        if initialization == "first-write"
        else torch.zeros_like(expected)
    )
    live, prefix, versions = {}, {}, Counter()
    for frame in result["trace"]:
        for g, orbit, phase, row, stage in frame["operations"]:
            key = g, orbit, phase, row
            item = live[key]
            pieces = len(support[g][orbit])
            plane = (0 if orbit == 0 else 1 if orbit == 1 else 3) + (
                phase if pieces == 2 else int(phase == 2)
            )
            if stage == "save-a":
                prefix[0, row] = item["value"].copy()
            elif stage == "save-b":
                prefix[1, row] = item["value"].copy()
            elif stage == "read-a":
                item["temporary"] = prefix[0, row].copy()
            elif stage == "real":
                item["value"] = item.pop("temporary") - item["value"]
            elif stage == "read-a-release":
                item["temporary"] = prefix.pop((0, row))
            elif stage == "read-b-release":
                item["temporary"] = prefix.pop((1, row))
            elif stage in ("subtract-a", "subtract-b"):
                item["value"] -= item.pop("temporary")
            elif stage == "reverse-subtract-a":
                item["value"] = item.pop("temporary") - item["value"]
            elif stage == "add-b":
                item["value"] += item.pop("temporary")
            elif stage in ("state-read", "first-acquire"):
                assert versions[plane, row] == g
                if stage == "state-read":
                    item["previous"] = state[plane, row].float().numpy().copy()
                else:
                    assert g == 0
            elif stage == "source-scale":
                item["value"] *= alpha[g, orbit, row]
            elif stage == "weight-scale":
                item["value"] *= beta[g, orbit]
            elif stage == "state-add":
                item["value"] += item.pop("previous")
            elif stage == "zero-test":
                item["zero"] = item["value"] == 0
            elif stage == "zero-select":
                item["value"][item.pop("zero")] = np.float32(0)
            elif stage == "narrow":
                item["stored"] = torch.from_numpy(item["value"]).to(dtype)
            elif stage == "state-write":
                state[plane, row] = item.get("stored", torch.from_numpy(item["value"]))
                versions[plane, row] += 1
            elif stage != "widen":
                raise AssertionError(stage)
            if stage == "state-write" or stage == "save-a":
                del live[key]
        if frame["incoming"] is not None:
            g, orbit, phase, row = frame["incoming"]
            live[g, orbit, phase, row] = dict(
                value=products[g][orbit][phase][row].astype(np.float32)
            )
    assert not prefix and not live and set(versions.values()) == {3}
    assert len(versions) == 15
    assert result["prefix_arena_bytes"] == 2 * 3 * 512
    np.testing.assert_array_equal(
        state.float().numpy().view(np.uint32), expected.float().numpy().view(np.uint32)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(product_layout="implicit"),
        dict(karatsuba_sign=True),
        dict(karatsuba_sign=0),
    ],
)
def test_undeclared_forms_and_signs_reject(kwargs):
    support, _, _ = fixture(-1)
    with pytest.raises(ValueError):
        packets(support, narrow=True, **kwargs)


def test_real_and_complex_plane_topology_cannot_change_across_k():
    with pytest.raises(ValueError):
        packets(
            ((((True,),),), (((True,), (True,)),)),
            narrow=True,
            product_layout="packed-components-v1",
        )
