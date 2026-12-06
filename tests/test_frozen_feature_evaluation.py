import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from frozen_feature_evaluation import evaluate, load_gallery


def test_frozen_gallery_integrity_checkpoint_binding_and_labels(tmp_path):
    checkpoint = dict(
        repository="test",
        revision="fixed",
        files_sha256={"model": "x"},
        preprocessing={"input_size": [3, 256, 256]},
    )
    features = np.zeros((8, 384), np.float32)
    features[:, 0] = 1
    labels = np.arange(8, dtype=np.int64)
    path = tmp_path / "gallery.npz"
    np.savez_compressed(path, features=features, labels=labels)
    report = dict(
        status="complete",
        checkpoint=checkpoint,
        gallery_dataset=dict(targets=labels.tolist()),
        gallery_sha256=digest(path),
    )
    archive = tmp_path / "report.json.gz"
    payload = json.dumps(report).encode()
    archive.write_bytes(gzip.compress(payload))
    manifest = dict(
        gallery_sha256=digest(path),
        report_archive_sha256=digest(archive),
        report_payload_sha256=hashlib.sha256(payload).hexdigest(),
    )
    (tmp_path / "task-evidence.json").write_text(json.dumps(manifest))
    actual, targets, _ = load_gallery(tmp_path, checkpoint)
    np.testing.assert_array_equal(actual.numpy(), features)
    np.testing.assert_array_equal(targets.numpy(), labels)
    with pytest.raises(ValueError, match="checkpoint mismatch: revision"):
        load_gallery(tmp_path, dict(checkpoint, revision="changed"))
    np.savez_compressed(path, features=features, labels=labels[::-1])
    with pytest.raises(ValueError, match="unchanged gallery"):
        load_gallery(tmp_path, checkpoint)
    manifest["gallery_sha256"] = digest(path)
    report["gallery_sha256"] = digest(path)
    payload = json.dumps(report).encode()
    archive.write_bytes(gzip.compress(payload))
    manifest.update(
        report_archive_sha256=digest(archive),
        report_payload_sha256=hashlib.sha256(payload).hexdigest(),
    )
    (tmp_path / "task-evidence.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="relabeled"):
        load_gallery(tmp_path, checkpoint)


def test_task_metrics_are_computed_from_changed_descriptors_not_source_error():
    gallery = torch.tensor([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5)
    gallery_labels = torch.tensor([0] * 5 + [1] * 5)
    reference = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    changed = np.array([[0.0, 2.0], [0.0, 0.5]], np.float32)
    metrics, arrays = evaluate(
        changed,
        torch.tensor([0, 1]),
        gallery,
        gallery_labels,
        reference,
        np.array([0, 1]),
    )
    assert metrics["correct"] == metrics["native_prediction_agreement"] == 1
    assert metrics["mean_feature_cosine"] == 0.5
    np.testing.assert_array_equal(arrays["neighbors"], [[5, 6, 7, 8, 9]] * 2)
    np.testing.assert_allclose(arrays["relative_feature_l2"], [np.sqrt(5), 0.5])


def test_zero_descriptor_is_rejected_rather_than_assigned_a_finite_cosine():
    gallery = torch.ones((5, 2))
    with pytest.raises(ArithmeticError):
        evaluate(
            np.zeros((1, 2), np.float32),
            torch.tensor([0]),
            gallery,
            torch.zeros(5, dtype=torch.int64),
            np.ones((1, 2), np.float32),
            np.array([0]),
        )
