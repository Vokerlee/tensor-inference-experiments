from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from packet_byte_receiver import Receiver
from ragged_affine_projection import prepare_weights, project


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_decoded_packets_feed_exact_ragged_projections_and_charge_repeated_reads(
    device,
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)
    rng = np.random.default_rng(625)
    values = torch.from_numpy(rng.standard_normal((19, 320), dtype=np.float32)).to(
        device, torch.bfloat16
    )
    weights = prepare_weights(rng.standard_normal((137, 320), dtype=np.float32))
    for arithmetic, mean in (("reference", "none"), ("fp32", "valid")):
        expected, old = project(
            values, weights, bits=9, arithmetic=arithmetic, mean=mean
        )
        actual, record = project(
            values,
            weights,
            bits=9,
            arithmetic=arithmetic,
            mean=mean,
            receiver=Receiver(),
        )
        np.testing.assert_array_equal(
            actual.cpu().numpy().view(np.uint32), expected.cpu().numpy().view(np.uint32)
        )
        np.testing.assert_array_equal(
            actual.to(torch.bfloat16).float().cpu().numpy().view(np.uint32),
            expected.to(torch.bfloat16).float().cpu().numpy().view(np.uint32),
        )
        for key in (
            "source_grid_sha256",
            "weight_grid_sha256",
            "offset_metadata_sha256",
        ):
            assert record[key] == old[key]
        work = record["receiver_work"]
        assert work["packet_evidence"]["contexts"] == 2
        assert work["packet_evidence"]["source_code_words"] == 19 * 320
        assert (
            work["packet_evidence"]["compact_reference_code_words_verified"]
            == 3 * 19 * 320
        )
        assert work["products"]["additional_policy_matrix_products"] == 0
        for storage in work["packet_storage"].values():
            for layout in ("stream", "row_aligned"):
                for width, count in storage[layout + "_beats"].items():
                    assert storage[layout + "_arg_read_beats"][width] == 2 * count


def test_full_sweep_emits_layout_statistics_once_per_source_not_per_n_panel():
    rng = np.random.default_rng(413)
    values = torch.from_numpy(rng.standard_normal((5, 320), dtype=np.float32))
    weights = prepare_weights(rng.standard_normal((137, 320), dtype=np.float32))
    captured = []
    expected, _ = project(values, weights, bits=9)
    actual, record = project(
        values,
        weights,
        bits=9,
        receiver=Receiver(full_sweep=True, on_context=captured.append),
    )
    np.testing.assert_array_equal(
        actual.numpy().view(np.uint32), expected.numpy().view(np.uint32)
    )
    assert len(captured) == 2
    assert [r["valid_k"] for r in captured] == [256, 64]
    assert all(len(r["controls"]) == 17 for r in captured)
    assert (
        record["receiver_work"]["packet_evidence"][
            "compact_reference_code_words_verified"
        ]
        == 17 * 5 * 320
    )
    assert (
        record["receiver_work"]["packet_evidence"][
            "aligned_reference_code_words_verified"
        ]
        == 6 * 5 * 320
    )
    for r in captured:
        for control in r["controls"].values():
            assert len(control["compact_row_bytes"]) == 5
