"""Reject corrupted counts, geometry denominators and input identities."""

from copy import deepcopy
import inspect
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_banked_feeder
from profile_banked_feeder import profile_rows, summarize


@pytest.mark.parametrize(
    "mutation", [None, "count", "summary", "source", "duplicate", "drop"]
)
def test_independent_histograms_and_mutation_rejection(tmp_path, mutation):
    path = tmp_path / "input.json"
    op = dict(
        name="conv",
        dimensions=2,
        channels=32,
        outputs=256,
        groups=1,
        kernel=[3, 3],
        dilation=[1, 1],
        input_shape=[1, 32, 8, 8],
        output_shape=[1, 256, 8, 8],
        macs=64 * 256 * 32 * 9,
    )
    path.write_text(
        json.dumps(dict(model="test", geometry=dict(convolution_calls=[op])))
    )
    identity, rows = profile_rows(path)
    report = dict(
        schema="conditional-banked-feeder-v1",
        sources=[identity],
        rows=rows,
        summary=summarize(rows),
    )
    report = deepcopy(report)
    if mutation == "count":
        report["rows"][0]["phase_counts"]["linear"]["reordered"] += 1
    if mutation == "summary":
        report["summary"][0]["convolution_macs"] += 1
    if mutation == "source":
        report["sources"][0]["sha256"] = "0" * 64
    if mutation == "duplicate":
        report["rows"].append(report["rows"][0])
    if mutation == "drop":
        report["rows"].pop()
    if mutation:
        with pytest.raises((AssertionError, ValueError, KeyError)):
            audit_banked_feeder.audit(report, [path])
    else:
        assert (
            audit_banked_feeder.audit(report, [path])["supported_configurations"] == 6
        )


def test_auditor_imports_neither_producer_nor_tensor_libraries():
    source = inspect.getsource(audit_banked_feeder)
    for name in [
        "from banked_feeder",
        "from profile_banked_feeder",
        "import torch",
        "import numpy",
    ]:
        assert name not in source
