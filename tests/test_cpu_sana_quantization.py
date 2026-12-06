from pathlib import Path
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpu_sana_quantization import convolution, modified


@pytest.mark.parametrize("mode", ("raw-post8", "producer-pre8"))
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
