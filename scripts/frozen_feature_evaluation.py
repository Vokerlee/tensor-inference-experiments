"""Verified reuse of an existing frozen gallery and deterministic task metrics."""

import gzip
import hashlib
import json

import numpy as np
import torch

from array_evidence_audit import digest
from feature_benchmark import nearest


def load_gallery(directory, checkpoint):
    manifest = json.loads((directory / "task-evidence.json").read_text())
    archive = directory / "report.json.gz"
    gallery = directory / "gallery.npz"
    if digest(archive) != manifest["report_archive_sha256"]:
        raise ValueError("gallery producer report archive changed")
    payload = gzip.decompress(archive.read_bytes())
    if hashlib.sha256(payload).hexdigest() != manifest["report_payload_sha256"]:
        raise ValueError("gallery producer report payload changed")
    report = json.loads(payload)
    if (
        report["status"] != "complete"
        or digest(gallery) != manifest["gallery_sha256"]
        or report["gallery_sha256"] != manifest["gallery_sha256"]
    ):
        raise ValueError("a complete, unchanged gallery is required")
    for key in ("repository", "revision", "files_sha256", "preprocessing"):
        # JSON normalizes tuples in the current preprocessing configuration.
        if json.loads(json.dumps(checkpoint[key])) != report["checkpoint"][key]:
            raise ValueError(f"gallery and query checkpoint mismatch: {key}")
    with np.load(gallery, allow_pickle=False) as arrays:
        features, labels = arrays["features"].copy(), arrays["labels"].copy()
    if (
        features.ndim != 2
        or features.shape[1] != 384
        or labels.shape != (len(features),)
        or labels.dtype.kind not in "iu"
        or not np.isfinite(features).all()
        or np.any(np.linalg.norm(features.astype(np.float64), axis=1) == 0)
        or labels.tolist() != report["gallery_dataset"]["targets"]
    ):
        raise ValueError("invalid or relabeled frozen gallery")
    return (
        torch.from_numpy(features),
        torch.from_numpy(labels).long(),
        dict(
            gallery_sha256=manifest["gallery_sha256"],
            producer_report_payload_sha256=manifest["report_payload_sha256"],
            gallery_dataset=report["gallery_dataset"],
            query_reference_dtype="CPU FP32; original gallery was produced in GPU BF16",
            verified_scope="gallery, producer report and checkpoint/preprocessing; old query shards are not consumed",
        ),
    )


def evaluate(
    features, labels, gallery, gallery_labels, reference, reference_prediction
):
    values = torch.from_numpy(features)
    predictions, neighbors, similarities = nearest(values, gallery, gallery_labels)
    actual, baseline = features.astype(np.float64), reference.astype(np.float64)
    norms = np.linalg.norm(baseline, axis=1)
    actual_norms = np.linalg.norm(actual, axis=1)
    if np.any(norms == 0) or np.any(actual_norms == 0) or not np.isfinite(actual).all():
        raise ArithmeticError("finite descriptors and nonzero reference norms required")
    errors = np.linalg.norm(actual - baseline, axis=1) / norms
    cosine = np.sum(actual * baseline, axis=1) / (actual_norms * norms)
    if not np.isfinite(cosine).all():
        raise ArithmeticError("nonzero finite descriptors required")
    metrics = dict(
        queries=len(features),
        correct=int((predictions == labels).sum()),
        native_prediction_agreement=int(
            (predictions.numpy() == reference_prediction).sum()
        ),
        mean_relative_feature_l2=float(errors.mean()),
        maximum_relative_feature_l2=float(errors.max()),
        mean_feature_cosine=float(cosine.mean()),
    )
    arrays = dict(
        features=features,
        predictions=predictions.numpy(),
        neighbors=neighbors.numpy(),
        similarities=similarities.numpy(),
        relative_feature_l2=errors,
        feature_cosine=cosine,
    )
    return metrics, arrays
