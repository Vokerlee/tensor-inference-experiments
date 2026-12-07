import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_bounded_ltx_refinement import verify_weight_capture


def test_provenance_only_refresh_is_allowed_but_changed_native_data_is_rejected(
    tmp_path,
):
    original = dict(
        repository="repository",
        revision="pinned",
        settings={"steps": 50},
        checkpoint_files_sha256={"weights": "sha"},
        weights=[{"key": "weight"}],
        calls=[{"arrays_sha256": "source"}],
        final_latent_sha256="final",
        repeat_final_latent_sha256="final",
        native_repeat_matches_bytes=True,
        script_sha256="old",
    )
    payload = json.dumps(original).encode()
    path = tmp_path / "capture.json.gz"
    path.write_bytes(gzip.compress(payload))
    prior = dict(capture_report_sha256=hashlib.sha256(payload).hexdigest())
    current = copy.deepcopy(original)
    current["script_sha256"] = "new"
    assert (
        verify_weight_capture(path, current, prior)["payload_sha256"]
        == prior["capture_report_sha256"]
    )
    current["calls"][0]["arrays_sha256"] = "different"
    with pytest.raises(ValueError, match="calls"):
        verify_weight_capture(path, current, prior)
    with pytest.raises(ValueError, match="identity"):
        verify_weight_capture(path, original, dict(capture_report_sha256="0" * 64))
