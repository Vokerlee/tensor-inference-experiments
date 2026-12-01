"""An interrupted numerical trial must preserve completed inputs and mark incompleteness."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from decoder_trial import run


def test_later_failure_preserves_earlier_output_and_incomplete_status(tmp_path, monkeypatch):
    import decoder_trial

    monkeypatch.setattr(decoder_trial.os, "sync", lambda: None)
    values = np.ones((2, 3, 2, 2), dtype=np.float32)
    calls = 0

    def decode(value):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted")
        return value

    output = tmp_path / "trial"
    with pytest.raises(RuntimeError, match="interrupted"):
        run(output, {}, values, values, decode, {"original": lambda row: nullcontext()})
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == report["cases"][0]["status"] == "running"
    assert len(report["cases"][0]["per_input"]) == 1
    assert (output / "original/input-0000/arrays.npz").is_file()


def test_native_mismatch_cannot_be_accepted_as_reference(tmp_path):
    values = np.zeros((1, 3, 2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="captured reference"):
        run(tmp_path / "mismatch", {}, values, values, lambda x: x + 1,
            {"original": lambda row: nullcontext()})
