"""Exclusive two-dot receiver: same canonical grid, words and typed recurrence."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent46_receiver import prepare, replay


def tensors(channels, outputs):
    rng = np.random.default_rng(channels + outputs)

    def bf16(shape):
        return (
            torch.from_numpy(rng.standard_normal(shape, dtype=np.float32))
            .to(torch.bfloat16)
            .float()
            .numpy()
        )

    return bf16((3, channels, 6, 6)), bf16((outputs, channels, 3, 3)), bf16((outputs,))


@pytest.mark.parametrize("channels,outputs", [(1, 7), (128, 129), (129, 3), (384, 7)])
@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
def test_exclusive_banks_and_shared_source_preserve_grid_and_all_output_words(
    channels, outputs, format
):
    torch.set_num_threads(2)
    x, w, bias = tensors(channels, outputs)
    original = prepare(w, bias, sign=-1)
    native = prepare(w, bias, sign=-1, product_layout="packed-components-v1")
    kwargs = dict(
        state_format=format,
        inverse_layout="ordered-column-rows",
        record_source_rows=True,
    )
    old, new = replay(x, original, **kwargs), replay(x, native, **kwargs)
    np.testing.assert_array_equal(
        old.output.view(np.uint32), new.output.view(np.uint32)
    )
    # N-tail selection belongs to the whole orbit, never to an individual panel.
    added_weights = 0
    for (first, panel, i, j), (codes, steps) in native.banks.items():
        old_codes, old_steps = original.banks[first, panel, i, j]
        np.testing.assert_array_equal(steps.view(np.uint32), old_steps.view(np.uint32))
        if (first, i, j) in native.packed_orbits:
            assert len(codes) == 2 and codes[0].shape[-1] <= 256
            np.testing.assert_array_equal(
                codes[0], np.concatenate((old_codes[0], -old_codes[1]), axis=1)
            )
            np.testing.assert_array_equal(
                codes[1], np.concatenate((old_codes[1], old_codes[0]), axis=1)
            )
            added_weights += old_codes[0].nbytes
        else:
            for a, b in zip(codes, old_codes, strict=True):
                np.testing.assert_array_equal(a, b)
        assert all(not c.flags.writeable for c in codes)
    assert (
        new.work["prepared_bank_payload_bytes"]
        == old.work["prepared_bank_payload_bytes"] + added_weights
    )
    removed_source, expected_vectors, saved_adds = 0, 0, 0
    for before, after in zip(old.source_statistics, new.source_statistics, strict=True):
        first = after["channel_start"]
        assert after["product_layout"] == "packed-components-v1"
        for a, b in zip(before["orbits"], after["orbits"], strict=True):
            assert all(a[key] == b[key] for key in a)
            selected = (first, *a["coordinate"]) in native.packed_orbits
            if selected:
                k = a["codes"]["shape"][-1]
                removed_source += len(x) * k
                assert b["physical_codes"]["shape"] == [len(x), 2 * k]
                saved_adds += 3 * len(x) * outputs
        for a, b in zip(before["panels"], after["panels"], strict=True):
            for source, old_orbit, orbit in zip(
                before["orbits"], a["orbits"], b["orbits"], strict=True
            ):
                if orbit["product_layout"] == "packed-components":
                    count = int(np.any(source["code_support"][:2], axis=0).sum())
                    assert orbit["issued_vectors_by_piece"] == [count, count]
                    assert (
                        orbit["logical_weight_support"] == old_orbit["weight_support"]
                    )
                    expected_vectors += 2 * count
                else:
                    assert (
                        orbit["issued_vectors_by_piece"]
                        == old_orbit["issued_vectors_by_piece"]
                    )
                    expected_vectors += sum(old_orbit["issued_vectors_by_piece"])
    assert new.work["issued_vectors"] == expected_vectors
    assert (
        new.work["peak_encoded_source_bytes"]
        == old.work["peak_encoded_source_bytes"] - removed_source
    )
    assert new.work["source_packing_scalar_assignments"] == 2 * removed_source
    assert (
        new.work["integer_recombine_scalar_additions"]
        == old.work["integer_recombine_scalar_additions"] - saved_adds
    )
    for field in (
        "current_range_values",
        "observer_scalar_maximum_comparisons",
        "source_code_values",
        "integer_code_sum_additions",
        "scalar_scale_multiplies",
        "coordinate_state_read_bytes",
        "coordinate_state_write_bytes",
    ):
        assert new.work[field] == old.work[field]
    assert new.work["fixed_fp32_return_bytes"] == 512 * expected_vectors
    assert new.work["policy_matrix_products"] == 0
    assert bool(native.packed_orbits) == (channels != 129)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("guard", ["fixed-half", "sum-aware"])
def test_zero_sources_and_zero_prepared_panel_preserve_whole_n_fallback(sign, guard):
    x, w, bias = tensors(17, 129)
    w[-1] = 0  # One dead panel forbids packing this entire source orbit.
    old = prepare(w, bias, sign=sign, weight_guard=guard)
    new = prepare(
        w, bias, sign=sign, weight_guard=guard, product_layout="packed-components-v1"
    )
    assert not new.packed_orbits
    kwargs = dict(
        source_guard=guard, inverse_layout="packed-column", state_format="bf16"
    )
    for source in (x, np.zeros_like(x)):
        a, b = replay(source, old, **kwargs), replay(source, new, **kwargs)
        np.testing.assert_array_equal(
            a.output.view(np.uint32), b.output.view(np.uint32)
        )
        assert a.work["issued_vectors"] == b.work["issued_vectors"]
        assert b.work["source_packing_scalar_assignments"] == 0
        assert b.work["peak_source_packing_transient_bytes"] == 0


def test_reconstruction_and_unknown_layout_are_rejected():
    x, w, _ = tensors(1, 1)
    with pytest.raises(ValueError):
        prepare(w, product_layout="two-products-free")
    p = prepare(w, product_layout="packed-components-v1")
    with pytest.raises(ValueError):
        replay(x, p, reconstruct_equal_rows=True)


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
def test_model_adapter_batches_stitches_and_passes_independent_header_audit(
    tmp_path, format
):
    import gzip
    import json
    from functools import partial

    from array_evidence_audit import digest
    from audit_coherent46_headers import audit
    from cpu_sana_axis_sharing import convolution

    _, weight, bias = tensors(17, 7)
    values = torch.arange(17 * 8 * 8).reshape(1, 17, 8, 8).bfloat16() / 1024
    options = dict(
        axis="row",
        mode="coherent46",
        precombine=False,
        regions_per_batch=3,
        run_policy=partial(
            replay,
            source_guard="sum-aware",
            state_format=format,
            inverse_layout="ordered-column-rows",
        ),
    )
    original, _ = convolution(
        values,
        weight,
        bias,
        **options,
        prepare_policy=partial(prepare, sign=-1, weight_guard="sum-aware"),
    )
    records, preparations = [], []

    def once(*args, **kwargs):
        preparations.append(1)
        return prepare(
            *args,
            **kwargs,
            sign=-1,
            weight_guard="sum-aware",
            product_layout="packed-components-v1",
        )

    current, work = convolution(
        values,
        weight,
        bias,
        **options,
        prepare_policy=once,
        observe=lambda item: records.append(dict(case="packed", layer="one", **item)),
    )
    assert preparations == [1]
    np.testing.assert_array_equal(
        original.float().numpy().view(np.uint32),
        current.float().numpy().view(np.uint32),
    )
    headers = tmp_path / "headers.jsonl.gz"
    headers.write_bytes(
        gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode())
    )
    report = dict(
        status="complete",
        settings=dict(regions_per_batch=3),
        headers=headers.name,
        headers_sha256=digest(headers),
        cases=[
            dict(
                case="packed",
                status="complete",
                coherent46_guards=dict(source="sum-aware", weight="sum-aware"),
                complex_karatsuba_sign=-1,
                complex_product_layout="packed-components-v1",
                coordinate_state_format=format,
                coordinate_inverse_layout="ordered-column-rows",
                consumer_execution_order="panel,column,K,orbit,piece,row",
                consumer_column_order=[0, 1, 2, 3, 5],
                inverse_region_order="one-row-at-a-time",
                calls=[
                    dict(
                        layer="one",
                        input_shape=[1, 17, 8, 8],
                        output_shape=[1, 7, 8, 8],
                        work=work,
                    )
                ],
            )
        ],
    )
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    assert (
        audit(path)["cases"]["packed"]["totals"]["array_vectors"]
        == work["issued_vectors"]
    )
