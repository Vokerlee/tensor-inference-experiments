from pathlib import Path
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpu_sana_quantization import convolution, modified


@pytest.mark.parametrize(
    "mode",
    (
        "raw-post8",
        "producer-pre8",
        "zero-point8",
        "adaptive9-s8",
        "range-carry-s4-g1",
        "range-carry-s8-g1",
        "range-carry-s8-g1.5",
    ),
)
def test_chunking_preserves_complete_convolution_bits_and_logical_work(mode):
    rng = np.random.default_rng(78)
    values = torch.from_numpy(
        rng.normal(size=(1, 32, 8, 12)).astype(np.float32)
    ).bfloat16()
    weights = rng.normal(size=(128, 32, 3, 3)).astype(np.float32)
    a, aw = convolution(values, weights, mode=mode, regions_per_batch=1)
    b, bw = convolution(values, weights, mode=mode, regions_per_batch=3)
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    for key in (
        "low_vectors",
        "high_vectors",
        "issued_vectors",
        "merged_coordinate_vectors",
        "actual_zero_product_rows",
        "actual_one_product_rows",
        "actual_two_product_rows",
    ):
        assert aw[key] == bw[key]
    assert (
        aw["issued_vectors"]
        == aw["actual_one_product_rows"] + 2 * aw["actual_two_product_rows"]
    )


def test_policy_patch_restores_original_forward_after_exception():
    model = torch.nn.Module()
    model.conv = torch.nn.Conv2d(32, 128, 3, padding=1).bfloat16().eval()
    values = torch.randn(1, 32, 8, 8).bfloat16()
    with torch.inference_mode():
        expected = model.conv(values).clone()
    records = []
    with pytest.raises(RuntimeError, match="interrupt"):
        with modified(model, ["conv"], records, mode="raw-post8"):
            assert model.conv(values).shape == expected.shape
            raise RuntimeError("interrupt")
    with torch.inference_mode():
        actual = model.conv(values)
    assert torch.equal(actual, expected) and len(records) == 1
    observed = records[0]
    assert observed["input_statistics"]["values"] == values.numel()
    assert len(observed["source_batches"]) == 1


def test_source_diagnostics_preserve_outputs_and_cover_patch_groups():
    rng = np.random.default_rng(80)
    values = torch.from_numpy(
        rng.normal(size=(1, 32, 8, 12)).astype(np.float32)
    ).bfloat16()
    weights = rng.normal(size=(128, 32, 3, 3)).astype(np.float32)
    a, aw = convolution(values, weights, mode="producer-pre8", regions_per_batch=3)
    records = []
    b, bw = convolution(
        values,
        weights,
        mode="producer-pre8",
        regions_per_batch=3,
        source_records=records,
    )
    assert torch.equal(a.view(torch.int16), b.view(torch.int16)) and aw == bw
    assert len(records) == 2
    locations = [tuple(p) for batch in records for p in batch["locations_yx"]]
    assert locations == [(y, x) for y in range(0, 8, 4) for x in range(0, 12, 4)]
    assert all(len(batch["stripes"]) == 1 for batch in records)


def test_fixed_headroom_is_chunk_invariant_and_does_not_change_raw_control():
    rng = np.random.default_rng(81)
    values = torch.from_numpy(
        rng.normal(size=(1, 32, 8, 8)).astype(np.float32)
    ).bfloat16()
    weights = rng.normal(size=(128, 32, 3, 3)).astype(np.float32)
    a, aw = convolution(
        values, weights, mode="producer-pre8", headroom=0, regions_per_batch=1
    )
    b, bw = convolution(
        values, weights, mode="producer-pre8", headroom=0, regions_per_batch=4
    )
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert aw["issued_vectors"] == bw["issued_vectors"]
    a, aw = convolution(values, weights, mode="raw-post8", headroom=0)
    b, bw = convolution(values, weights, mode="raw-post8", headroom=6)
    assert torch.equal(a.view(torch.int16), b.view(torch.int16)) and aw == bw


@pytest.mark.parametrize("observer", ("l1-log", "exponent-only", "energy-log"))
def test_dynamic_observer_is_chunk_invariant_and_preserves_raw_control(observer):
    rng = np.random.default_rng(815)
    values = torch.from_numpy(
        rng.normal(size=(1, 32, 8, 8)).astype(np.float32)
    ).bfloat16()
    weights = rng.normal(size=(128, 32, 3, 3)).astype(np.float32)
    records = []
    a, aw = convolution(
        values,
        weights,
        mode="producer-pre8",
        observer=observer,
        tolerance_bits=4,
        regions_per_batch=1,
    )
    b, bw = convolution(
        values,
        weights,
        mode="producer-pre8",
        observer=observer,
        tolerance_bits=4,
        regions_per_batch=4,
        source_records=records,
    )
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert aw["issued_vectors"] == bw["issued_vectors"]
    decisions = [
        stripe["statistics"]["selection"]
        for batch in records
        for stripe in batch["stripes"]
    ]
    assert sum(d["source_windows"] for d in decisions) == 16
    assert all(
        d["observer"] == observer and d["unavailable_windows"] == 0 for d in decisions
    )
    raw, rw = convolution(values, weights, mode="raw-post8", observer=observer)
    fixed, fw = convolution(values, weights, mode="raw-post8")
    assert torch.equal(raw.view(torch.int16), fixed.view(torch.int16)) and rw == fw


@pytest.mark.parametrize("observer", ("fixed", "exponent-only", "l1-log"))
def test_owned_source_preserves_convolution_bits_work_and_gathered_codes(
    observer, monkeypatch
):
    from producer_owned_activation import own
    import cpu_sana_quantization

    rng = np.random.default_rng(814)
    values = torch.from_numpy(
        rng.normal(size=(1, 257, 8, 8)).astype(np.float32)
    ).bfloat16()
    weights = rng.normal(size=(128, 257, 3, 3)).astype(np.float32)
    expected_records = []
    expected, expected_work = convolution(
        values,
        weights,
        mode="producer-pre8",
        observer=observer,
        tolerance_bits=4,
        source_records=expected_records,
        regions_per_batch=3,
    )
    encoded = own(values)

    def forbidden(*args, **kwargs):
        raise AssertionError("owned reader must not requantize")

    monkeypatch.setattr(cpu_sana_quantization, "quantize", forbidden)
    records = []
    actual, work = convolution(
        encoded,
        weights,
        mode="producer-pre8",
        observer=observer,
        tolerance_bits=4,
        source_records=records,
        regions_per_batch=3,
    )
    assert (
        torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        and work == expected_work
    )
    for a, b in zip(records, expected_records, strict=True):
        assert (
            a["tagged_codes"] == b["tagged_codes"]
            and a["tagged_headers"] == b["tagged_headers"]
        )
        assert (
            a["grid_statistics"] == b["grid_statistics"]
            and a["stripes"] == b["stripes"]
        )
        assert a["raw_patch_identity"] is None
    with pytest.raises(ValueError, match="no hidden BF16"):
        convolution(encoded, weights, mode="raw-post8")


@pytest.mark.parametrize("observer", ("fixed", "exponent-only"))
def test_owned_writer_preserves_complete_residual_block_and_restores_forwards(observer):
    from diffusers.models.autoencoders.autoencoder_dc import ResBlock

    model = torch.nn.Module()
    model.block = (
        ResBlock(128, 128, norm_type="rms_norm", act_fn="silu").bfloat16().eval()
    )
    values = torch.randn(1, 128, 8, 8).bfloat16()
    names = ["block.conv1", "block.conv2"]
    reference_records = []
    with torch.inference_mode(), modified(
        model,
        names,
        reference_records,
        mode="producer-pre8",
        observer=observer,
        tolerance_bits=4,
    ):
        expected = model.block(values)
    original = model.block.nonlinearity.forward
    records = []
    graphs = []
    with torch.inference_mode(), modified(
        model,
        names,
        records,
        mode="producer-pre8",
        observer=observer,
        tolerance_bits=4,
        source_placement="writer",
        graph_records=graphs,
    ):
        actual = model.block(values)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    for a, b in zip(records, reference_records, strict=True):
        assert a["work"] == b["work"] and a["input_statistics"] == b["input_statistics"]
    assert records[1]["source_storage"]["stored_full_input_bf16_values"] == 0
    assert records[1]["source_storage"]["stored_global_i32_exponent_values"] == 0
    assert model.block.nonlinearity.forward == original
    assert graphs[0]["layers"]["block.conv2"]["writer_eligible"]
    with pytest.raises(RuntimeError, match="stop"):
        with modified(
            model, names, [], mode="producer-pre8", source_placement="writer"
        ):
            raise RuntimeError("stop")
    assert model.block.nonlinearity.forward == original


def test_graph_routes_select_the_visible_matrix_only_source_and_opposite_control():
    from diffusers.models.autoencoders.autoencoder_dc import ResBlock

    model = torch.nn.Module()
    model.block = (
        ResBlock(128, 128, norm_type="rms_norm", act_fn="silu").bfloat16().eval()
    )
    values = torch.randn(1, 128, 4, 4).bfloat16()
    for policy, modes in [
        ("eligible", ["raw-post8", "producer-pre8"]),
        ("shared", ["producer-pre8", "raw-post8"]),
    ]:
        records = []
        with torch.inference_mode(), modified(
            model,
            ["block.conv1", "block.conv2"],
            records,
            mode="producer-pre8",
            route_policy=policy,
        ):
            model.block(values)
        assert [r["source_mode"] for r in records] == modes


@pytest.mark.parametrize(
    "mode",
    (
        "adaptive9-s1",
        "adaptive9-s4",
        "adaptive9-s8",
        "range-carry-s4-g1",
        "range-carry-s8-g1",
        "range-carry-s8-g1.5",
    ),
)
def test_degree_trace_is_observational_for_complete_convolution(mode):
    rng = np.random.default_rng(945)
    values = torch.from_numpy(
        rng.normal(size=(1, 32, 8, 12)).astype(np.float32)
    ).bfloat16()
    weights = rng.normal(size=(128, 32, 3, 3)).astype(np.float32)
    expected, ew = convolution(values, weights, mode=mode, regions_per_batch=4)
    batches = []
    actual, work = convolution(
        values,
        weights,
        mode=mode,
        regions_per_batch=4,
        post_trace=lambda locations, rows: batches.append((locations, rows)),
    )
    assert (
        torch.equal(actual.view(torch.int16), expected.view(torch.int16)) and ew == work
    )
    assert [p for locations, _ in batches for p in locations] == [
        (y, x) for y in range(0, 8, 4) for x in range(0, 12, 4)
    ]
    assert (
        sum(int(row["selected_degree"].sum()) for _, rows in batches for row in rows)
        == work["padded_vector_correction_steps"]
    )


@pytest.mark.parametrize(
    "mode",
    (
        "service-s8-half-b8",
        "service-s8-half-b32",
        "service-s8-one-b8",
        "service-s8-one-b32",
    ),
)
def test_service_trace_is_observational_with_fixed_batch_contract(mode):
    rng = np.random.default_rng(945)
    values = torch.from_numpy(
        rng.normal(size=(1, 32, 8, 12)).astype(np.float32)
    ).bfloat16()
    weights = rng.normal(size=(256, 32, 3, 3)).astype(np.float32)
    expected, ew = convolution(values, weights, mode=mode, regions_per_batch=4)
    batches = []
    actual, work = convolution(
        values,
        weights,
        mode=mode,
        regions_per_batch=4,
        post_trace=lambda locations, rows: batches.append((locations, rows)),
    )
    assert (
        torch.equal(actual.view(torch.int16), expected.view(torch.int16)) and ew == work
    )
    source_steps = sum(
        int(r["selected_degree"].sum()) for _, rows in batches for r in rows
    )
    assert 2 * source_steps == work["padded_vector_correction_steps"]
    assert work["high_vectors"] == work["actual_two_product_rows"] == 0
    assert work["peak_prepared_weight_sum_bytes"] == 0
    # Batch size is part of this adaptive protocol: no unsupported chunk-invariance claim.
