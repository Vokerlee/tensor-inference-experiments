"""Layer integration must preserve decisions and restore replaced forwards."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_filter_context import routed


@pytest.mark.parametrize(
    "mode,format",
    [
        ("f2", None),
        ("sfc46", None),
        ("auto", "dyadic3"),
        ("auto", "int8-r12"),
        ("auto", "ipot12-r12"),
    ],
)
def test_context_retains_actual_decisions_counters_and_restores_layers(
    tmp_path, mode, format
):
    torch.manual_seed(62724)
    layer = torch.nn.Conv2d(256, 129, 3, padding=1).eval()
    forward = layer.forward
    record = {"case": "test", "calls": []}
    with torch.no_grad(), routed(
        {"conv": layer},
        record,
        mode=mode,
        format=format,
        margin=1,
        tile_batch=3,
        output=tmp_path,
    ):
        output = layer(torch.randn(1, 256, 5, 7))
    assert layer.forward == forward and output.shape == (1, 129, 5, 7)
    call = record["calls"][0]
    assert call["regions"] == 4
    assert (
        call["integer_partial_vectors"]
        == call["product_execution"]["dense_row_n128_windows"]
    )
    with np.load(tmp_path / call["decisions"], allow_pickle=False) as arrays:
        assert arrays["selected_sfc46"].shape == (4,)
        assert int(arrays["selected_sfc46"].sum()) == call["selected_sfc46_regions"]
        assert ("estimated_f2" in arrays) == (mode == "auto")
    assert len(record["routed_weight_preparation"]) == (2 if mode == "auto" else 1)
    if format == "int8-r12":
        prepared = record["routed_weight_preparation"][0]
        assert prepared["observer_arithmetic"]["postscale_dtype"] == "torch.float32"
        assert len(prepared["decoded_factor_sha256"]) == 5
        assert call["maximum_fractional_residual_bytes"] > 0
        assert call["observer"]["integer_coefficient_multiplications"] > 0
        assert "scalar_multiplications" not in call["observer"]
    if format is not None and format.startswith("ipot"):
        prepared = record["routed_weight_preparation"][0]
        assert (
            prepared["observer_arithmetic"]["coefficient_encoding"] == "signed_pot_tags"
        )
        assert prepared["observer_arithmetic"]["coefficient_bits"] == 12
        assert call["observer"]["integer_coefficient_multiplications"] == 0
        assert call["observer"]["integer_coefficient_shift_selections"] > 0


def test_exception_restores_replaced_forward(tmp_path):
    layer = torch.nn.Conv2d(256, 129, 3, padding=1)
    narrow = torch.nn.Conv2d(32, 128, 3, padding=1)
    forward = layer.forward
    narrow_forward = narrow.forward
    with pytest.raises(RuntimeError, match="test interruption"):
        with torch.no_grad(), routed(
            {"conv": layer, "narrow": narrow},
            {"case": "x", "calls": []},
            mode="f2",
            format=None,
            margin=1,
            tile_batch=3,
            output=tmp_path,
        ):
            raise RuntimeError("test interruption")
    assert layer.forward == forward
    assert narrow.forward == narrow_forward


def test_shared_context_keeps_original_scale_hashes_and_epoch_evidence(
    tmp_path, monkeypatch
):
    import paired_bilinear_runtime as runtime

    torch.manual_seed(7409)
    layer = torch.nn.Conv2d(256, 129, 3, padding=1).eval()
    values = torch.randn(1, 256, 5, 7)
    monkeypatch.setattr(
        runtime, "choose", lambda a, b, margin: torch.arange(len(a)) % 2 == 0
    )
    rows = []
    results = []
    for shared in (False, True):
        record = {"case": "shared" if shared else "baseline", "calls": []}
        with torch.no_grad(), routed(
            {"conv": layer},
            record,
            mode="auto",
            format="ipot8-r12",
            margin=1,
            tile_batch=2,
            output=tmp_path,
            shared_weights=shared,
        ):
            results.append(layer(values))
        rows.append(record)
    assert torch.equal(*results)
    for before, after in zip(*(row["routed_weight_preparation"] for row in rows)):
        for key in (
            "weight_codes_sha256",
            "weight_scales_sha256",
            "decoded_factor_sha256",
        ):
            assert before[key] == after[key]
    bank = rows[1]["shared_weight_banks"][0]
    for family, key in zip(rows[1]["routed_weight_preparation"], ("first", "second")):
        for digest, physical in zip(
            family["logical_weight_plane_sha256"], bank[key + "_physical_planes"]
        ):
            assert digest == bank["physical_weight_plane_sha256"][physical]
    call = rows[1]["calls"][0]
    assert call["shared_receiver"]["conditional_saved_panel_requests"] > 0
    with np.load(tmp_path / call["decisions"], allow_pickle=False) as archive:
        assert "shared_epoch_000000_fused_panel_requests" in archive
        assert "shared_epoch_000001_fused_panel_requests" in archive


@pytest.mark.parametrize("stream", [False, True])
def test_offline_reference_keeps_current_observers_and_forces_only_choices(
    tmp_path, monkeypatch, stream
):
    import paired_bilinear_runtime as runtime
    from reference_policy import ReferencePolicy

    torch.manual_seed(7451)
    layer = torch.nn.Conv2d(256, 129, 3, padding=1).eval()
    values = torch.randn(1, 256, 5, 7)
    settings = dict(
        mode="auto",
        format="ipot8-r12",
        margin=1,
        tile_batch=3,
        output=tmp_path,
        shared_weights=True,
    )
    # Deliberately different reference choices make replay observable.
    original_choose = runtime.choose
    monkeypatch.setattr(
        runtime, "choose", lambda a, b, m: torch.zeros_like(a, dtype=torch.bool)
    )
    golden = {"case": "auto-r1-ipot8-r12-shared-bank", "calls": []}
    with torch.no_grad(), routed({"conv": layer}, golden, **settings):
        expected = layer(values)
    golden["status"] = "complete"
    golden["calls"][0]["input_index"] = 0
    # Restore a valid reference rule: a zero margin is prohibited, so derive
    # saved reference estimates consistent with the deliberate all-F2 choice.
    path = tmp_path / golden["calls"][0]["decisions"]
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["estimated_f2"] = np.zeros(4, np.float32)
    arrays["estimated_sfc46"] = np.ones(4, np.float32)
    np.savez_compressed(path, **arrays)
    import hashlib

    golden["calls"][0]["decisions_sha256"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    monkeypatch.setattr(
        runtime, "choose", lambda a, b, m: torch.ones_like(a, dtype=torch.bool)
    )
    pool = ReferencePolicy(golden, tmp_path)
    actual = {"case": "offline-control", "calls": []}
    with torch.no_grad(), routed(
        {"conv": layer},
        actual,
        **settings,
        stream_inverse=stream,
        reference_policy=pool
    ):
        output = layer(values + 0.125)
        actual["calls"][0]["input_index"] = 0
    call = actual["calls"][0]
    assert output.shape == expected.shape
    assert not torch.equal(output, expected)  # Current activations were retained.
    assert call["selected_sfc46_regions"] == 0
    assert call["reference_policy"]["regions_different_from_live_rule"] == 4
    assert call["observer"] == golden["calls"][0]["observer"]
    with np.load(tmp_path / call["decisions"], allow_pickle=False) as archive:
        assert archive["live_selected_sfc46"].all()
        assert not archive["selected_sfc46"].any()
        assert not np.array_equal(archive["estimated_f2"], arrays["estimated_f2"])
    assert actual["reference_policy"]["replayed_calls"] == 1
    monkeypatch.setattr(runtime, "choose", original_choose)
