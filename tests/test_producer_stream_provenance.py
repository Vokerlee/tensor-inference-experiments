from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_producer_coordinate_stream import STABLE_SOURCES, verify_parent_helpers
from array_evidence_audit import digest


def test_refactored_wrapper_is_recorded_but_changed_encoder_is_rejected(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    hashes = {}
    for name in (*STABLE_SOURCES, "producer_exact_winograd.py"):
        path = scripts / name
        path.write_text("original source")
        hashes[name] = digest(path)
    source = dict(source_sha256=hashes)
    wrapper = scripts / "producer_exact_winograd.py"
    wrapper.write_text("same arithmetic, extracted wrapper")
    revision = verify_parent_helpers(source, tmp_path)
    assert revision["unchanged"] is False
    assert revision["parent_sha256"] == hashes[wrapper.name]
    assert revision["current_sha256"] == digest(wrapper)
    (scripts / STABLE_SOURCES[0]).write_text("changed actual encoder")
    with pytest.raises(AssertionError):
        verify_parent_helpers(source, tmp_path)
