import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from frozen_spatial_sources import patches


def test_source_reader_never_requires_checkpoint_or_reference_tensor(tmp_path):
    source = tmp_path / "patches.npz"
    expected = np.ones((1, 2, 6, 6), np.float32)
    # Accessing this object reference with allow_pickle=False would fail.
    np.savez(
        source, patches=expected, reference_fp64=np.array([{"not-read": True}], object)
    )
    capture = tmp_path / "capture.json"
    capture.write_text(
        json.dumps(
            dict(
                operators=[
                    dict(
                        layer="conv", arrays="patches.npz", arrays_sha256=digest(source)
                    )
                ]
            )
        )
    )
    work = tmp_path / "work.json"
    work.write_text(
        json.dumps(
            dict(
                status="complete",
                captures=[
                    dict(
                        report="capture.json",
                        sha256=digest(capture),
                        checkpoint="absent/unreadable",
                    )
                ],
                operators=[
                    dict(capture=0, layer="conv", source_arrays_sha256=digest(source))
                ],
            )
        )
    )
    result = list(patches(tmp_path, work))
    assert len(result) == 1
    np.testing.assert_array_equal(result[0][1], expected)
