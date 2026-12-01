"""Detect malformed conversions and understated shared-source storage ledgers."""

from pathlib import Path
import copy
import hashlib
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_shared_source import audit_call, audit_convolution, audit_report, image_conversion
from report_winograd import scalar_metrics
from shared_source_quantization import quantize_source
from adaptive_source_quantization import quantize_source as adaptive


def test_numpy_image_conversion_matches_bf16_rounding_boundaries():
    source = torch.cat((torch.linspace(-3, 3, 20001), torch.tensor([0.0, -0.0, 0.00390625])))
    source = source.reshape(1, 1, 1, -1).bfloat16()
    expected = (source * 0.5 + 0.5).clamp(0, 1).float().numpy().transpose(0, 2, 3, 1)
    assert np.array_equal(image_conversion(source.float().numpy()), expected)


def test_storage_audit_includes_channel_tails_and_scale_bytes():
    _, stats = quantize_source(torch.ones(1, 37, 2, 3), bits=4)
    ledger = audit_call(stats, 4)
    assert ledger["logical_packed_code_bytes"] == 192
    assert ledger["scale_bytes_assuming_int16"] == 24
    with pytest.raises(ValueError, match="ledger"):
        audit_call({**stats, "logical_packed_code_bytes": 111}, 4)


def test_mixed_storage_audit_charges_mode_bitmap_and_reencode_work():
    _, stats = adaptive(torch.arange(37).reshape(1, 37, 1, 1).float())
    ledger = audit_call(stats, "auto")
    assert ledger["mode_bitmap_bytes"] == 1
    with pytest.raises(ValueError, match="mode_bitmap"):
        audit_call({**stats, "mode_bitmap_bytes": 0}, "auto")
    with pytest.raises(ValueError, match="mixed source"):
        audit_call({**stats, "int4_groups": 0, "int8_groups": 0}, "auto")


def test_f2_ledger_charges_physical_k_and_n_tails():
    row = {"input_shape": [1, 37, 6, 10], "output_shape": [1, 129, 6, 10],
           "K": 256, "N": 128, "mode": "on", "full_f2_input_transform_planes": 16,
           "dense_partial_vectors": 480, "integer_partial_vectors": 270,
           "elided_partial_vectors": 210}
    assert audit_convolution(row, "on") == (270, 480)
    with pytest.raises(ValueError, match="physical F2"):
        audit_convolution({**row, "dense_partial_vectors": 240}, "on")


def test_full_report_rejects_missing_reader_and_changed_metric(tmp_path):
    raw = np.linspace(-1, 1, 32, dtype=np.float32).reshape(1, 32, 1, 1)
    raw = torch.from_numpy(raw).bfloat16().float().numpy()
    images = image_conversion(raw)
    path = tmp_path / "arrays.npz"
    np.savez_compressed(path, raw=raw, images=images)
    row = {"index": 0, "arrays": "results/test/arrays.npz",
           "arrays_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "raw_vs_original": scalar_metrics(raw, raw),
           "image_vs_original": scalar_metrics(images, images)}
    _, stats = quantize_source(torch.from_numpy(raw), bits=8)
    case = {"case": "original", "status": "complete", "bits": None, "per_input": [row],
            "calls": [], "raw_vs_original": row["raw_vs_original"],
            "image_vs_original": row["image_vs_original"]}
    quantized = {**case, "case": "int8", "bits": 8,
                 "calls": [{"layer": "block", "input_index": 0, **stats}]}
    report = {"kind": "shared-block-source", "status": "complete", "count": 1,
              "blocks": ["block"], "cases": [case, quantized]}
    attachments = {"test/arrays.npz": path}
    assert len(audit_report(report, attachments, raw)[0]) == 2
    damaged = copy.deepcopy(report)
    damaged["cases"][1]["calls"] = []
    with pytest.raises(ValueError, match="every selected block"):
        audit_report(damaged, attachments, raw)
    damaged = copy.deepcopy(report)
    damaged["cases"][1]["image_vs_original"]["rmse"] = 0.1
    with pytest.raises(ValueError, match="rmse"):
        audit_report(damaged, attachments, raw)
