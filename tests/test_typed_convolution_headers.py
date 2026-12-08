"""Typed output storage must not reinterpret real-product input geometry."""

import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from convolution_context_headers import read_campaign
from convolution_residency import events
from test_audit_coherent46_headers import sample


@pytest.mark.parametrize("format", [None, "fp32", "fp16", "bf16"])
@pytest.mark.parametrize("active", [False, True])
def test_complete_complex_contexts_match_their_own_audit_without_patching(
    format, active, tmp_path
):
    path = sample(tmp_path, format=format, active=active)
    report = json.loads(path.read_text())
    label = "coherent46-both-sum" if format is None else "coherent46-packed-" + format
    report["cases"][0]["case"] = label
    header = path.parent / report["headers"]
    records = [
        json.loads(line) for line in gzip.decompress(header.read_bytes()).splitlines()
    ]
    for record in records:
        record["case"] = label
    header.write_bytes(
        gzip.compress(
            "".join(json.dumps(record) + "\n" for record in records).encode(), mtime=0
        )
    )
    report["headers_sha256"] = digest(header)
    path.write_text(json.dumps(report))
    _, methods = read_campaign(path, [label])
    item = methods[label]
    assert item["method"] == "complex46"
    contexts = item["contexts"]["one"]
    assert len(contexts) == 46
    assert all(not context.region_rows.flags.writeable for context in contexts)
    result = events("complex46", contexts, 1, 1, "lru")
    assert result["array_vectors"] == (46 if active else 0)
    assert result["pe_program_padded_code_bytes"] == 32768 * (46 if active else 0)
    with pytest.raises(ValueError):
        read_campaign(path, [label, label])
