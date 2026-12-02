"""Capture ownership, immutable attachment identities and typed array contracts."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ltx_capture_data import attachment, baseline, call, load


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(directory, parent=None):
    directory.mkdir()
    weight = np.ones((2, 1, 3, 3, 3), np.float32)
    data = dict(
        patches=np.ones((1, 1, 4, 6, 6), np.float32),
        native_regions=np.full((1, 2, 2, 4, 4), 27, np.float32),
        positions=np.zeros((1, 4), np.int64),
        bias=np.zeros(2, np.float32),
    )
    if parent is None:
        data["weight"] = weight
    np.savez_compressed(directory / "call.npz", **data)
    row = dict(
        layer="conv",
        samples=1,
        input_shape=[1, 1, 4, 6, 6],
        output_shape=[1, 2, 2, 4, 4],
        tile=[2, 4, 4],
        arrays="call.npz",
        arrays_sha256=digest(directory / "call.npz"),
        weight_sha256=hashlib.sha256(weight.tobytes()).hexdigest(),
    )
    np.savez_compressed(
        directory / "baseline.npz",
        rgb=np.zeros((9, 32, 32, 3), np.uint8),
        latent=np.zeros((1, 128, 2, 1, 1), np.float32),
        native_output=np.zeros((1, 3, 9, 32, 32), np.float32),
    )
    report = dict(
        schema=1,
        kind="ltx-native-convolution-capture",
        status="complete",
        checkpoint=dict(
            revision="pinned", config_sha256="config", weight_sha256="weights"
        ),
        calls=[row],
        settings=dict(frames=9, height=32, width=32),
        baseline=dict(
            arrays="baseline.npz",
            arrays_sha256=digest(directory / "baseline.npz"),
            latent_shape=[1, 128, 2, 1, 1],
            output_shape=[1, 3, 9, 32, 32],
        ),
    )
    if parent is not None:
        report["parent_capture_sha256"] = digest(parent / "report.json")
        previous = json.loads((parent / "report.json").read_text())["calls"][0]
        row.update(
            parent_weight_arrays=previous["arrays"],
            parent_weight_arrays_sha256=previous["arrays_sha256"],
        )
    (directory / "report.json").write_text(json.dumps(report))
    return report


def test_owned_and_inherited_weights_have_identical_numeric_inputs(tmp_path):
    parent, child = tmp_path / "parent", tmp_path / "child"
    fixture(parent)
    fixture(child, parent)
    _, own = call(load(parent), 0)
    _, inherited = call(load(child, parent=parent), 0)
    assert own.keys() == inherited.keys()
    for key in own:
        np.testing.assert_array_equal(own[key], inherited[key])
    assert baseline(load(child, parent=parent))["native_output"].shape == (
        1,
        3,
        9,
        32,
        32,
    )


def test_parent_must_be_declared_and_unchanged(tmp_path):
    parent, child = tmp_path / "parent", tmp_path / "child"
    fixture(parent)
    fixture(child, parent)
    with pytest.raises(ValueError, match="exactly when"):
        load(child)
    with pytest.raises(ValueError, match="exactly when"):
        load(parent, parent=parent)
    (parent / "report.json").write_text((parent / "report.json").read_text() + " ")
    with pytest.raises(ValueError, match="identity"):
        load(child, parent=parent)


def test_attachment_tampering_and_path_escape_are_rejected(tmp_path):
    fixture(tmp_path / "capture")
    capture = load(tmp_path / "capture")
    (capture.directory / "call.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        call(capture, 0)
    with pytest.raises(ValueError, match="escapes"):
        attachment(capture.directory, "../parent.npz", "unused")


def test_malformed_typed_arrays_are_rejected_even_with_updated_file_hash(tmp_path):
    directory = tmp_path / "capture"
    report = fixture(directory)
    with np.load(directory / "call.npz") as data:
        changed = {key: data[key] for key in data.files}
    changed["positions"] = changed["positions"].astype(np.float32)
    np.savez_compressed(directory / "call.npz", **changed)
    report["calls"][0]["arrays_sha256"] = digest(directory / "call.npz")
    (directory / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="positions"):
        call(load(directory), 0)


def test_partial_capture_and_invalid_indices_are_rejected(tmp_path):
    directory = tmp_path / "capture"
    report = fixture(directory)
    capture = load(directory)
    for index in (-1, 1, True):
        with pytest.raises(ValueError):
            call(capture, index)
    report["status"] = "running"
    (directory / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="complete"):
        load(directory)
