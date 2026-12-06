from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from post_control_batch_receiver import encode_source, prepare_control, replay
from post_control_rows import Recorder
from producer_batch_receiver import prepare


def test_candidate_degree_256_survives_compact_trace_without_wrapping():
    values = np.ones((16, 4, 256), np.float32)
    encoding, stats, rows = encode_source(values, mode="adaptive9-s8", record_rows=True)
    assert rows["candidate_degree"].dtype == np.uint16
    assert np.all(rows["candidate_degree"] == 256)
    assert np.all(rows["selected_degree"] == 0)
    assert np.all(encoding.precision == 8)
    assert stats["candidate_degree_histogram"][256] == 64


@pytest.mark.parametrize(
    "mode", ("adaptive9-s1", "adaptive9-s2", "adaptive9-s4", "adaptive9-s8")
)
def test_trace_does_not_change_bits_or_work_and_binds_decisions(mode):
    torch.set_num_threads(2)
    rng = np.random.default_rng(433)
    patches = (
        torch.from_numpy(rng.normal(size=(2, 32, 6, 6)).astype(np.float32))
        .bfloat16()
        .float()
        .numpy()
    )
    prepared = prepare_control(
        prepare(rng.normal(size=(128, 32, 3, 3)).astype(np.float32)), mode=mode
    )
    ordinary = replay(patches, prepared, mode=mode)
    traced = replay(patches, prepared, mode=mode, record_rows=True)
    np.testing.assert_array_equal(
        ordinary.output.view(np.uint32), traced.output.view(np.uint32)
    )
    assert ordinary.work == traced.work and ordinary.source_rows == ()
    rows = traced.source_rows[0]
    candidate, selected = rows["candidate_degree"], rows["selected_degree"]
    expected = np.where((candidate > 0) & (candidate <= int(mode[-1])), candidate, 0)
    np.testing.assert_array_equal(selected, expected)
    assert int(selected.sum()) == traced.work["padded_vector_correction_steps"]
    assert int(rows["live"].sum()) == traced.work["issued_vectors"]


def test_recorder_preserves_batch_order_and_candidate_width(tmp_path):
    recorder = Recorder()
    for candidate in (256, 7):
        recorder.add(
            "conv",
            [(0, 0)],
            [
                dict(
                    channel_start=0,
                    selected_degree=np.zeros((16, 4), np.uint8),
                    candidate_degree=np.full((16, 4), candidate, np.uint16),
                    live=np.ones((16, 4), np.uint8),
                )
            ],
        )
    record = recorder.save(tmp_path / "rows.npz", ["conv"])
    with np.load(tmp_path / "rows.npz", allow_pickle=False) as arrays:
        key = record["layers"][0]["groups"][0]["arrays"]["candidate_degree"]["key"]
        assert np.all(arrays[key][:, :4] == 256) and np.all(arrays[key][:, 4:] == 7)
    assert [b["windows"] for b in record["layers"][0]["batches"]] == [4, 4]


def test_recorder_rejects_missing_selected_layer(tmp_path):
    with pytest.raises(ValueError, match="every selected layer"):
        Recorder().save(tmp_path / "rows.npz", ["missing"])


def test_typed_extra_range_observations_preserve_fp32_bits(tmp_path):
    fields = (
        ("selected_degree", np.uint8),
        ("candidate_degree", np.uint16),
        ("live", np.uint8),
        ("coarse_step", np.float32),
    )
    recorder = Recorder(fields=fields)
    step = np.full((16, 4), np.nextafter(np.float32(1), np.float32(np.inf)), np.float32)
    recorder.add(
        "conv",
        [(0, 0)],
        [
            dict(
                channel_start=0,
                selected_degree=np.zeros((16, 4), np.uint8),
                candidate_degree=np.ones((16, 4), np.uint16),
                live=np.ones((16, 4), np.uint8),
                coarse_step=step,
            )
        ],
    )
    meta = recorder.save(tmp_path / "range.npz", ["conv"])
    with np.load(tmp_path / "range.npz", allow_pickle=False) as arrays:
        key = meta["layers"][0]["groups"][0]["arrays"]["coarse_step"]["key"]
        np.testing.assert_array_equal(arrays[key].view(np.uint32), step.view(np.uint32))
