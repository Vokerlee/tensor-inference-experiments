"""Read existing SANA/LTX source samples without opening model parameters.

All input archives and their parent captures are hash checked. This module
deliberately does not import a checkpoint/parameter reader or load weights.
Returned flattened FP32 arrays retain the original captured BF16 values.
"""

import json

import numpy as np

from array_evidence_audit import array_identity, digest


def report(path):
    value = json.loads(path.read_text())
    if value["status"] != "complete":
        raise ValueError("a complete frozen parent is required")
    return value


def sana_sources(root, capture, frozen):
    parent = report(capture / "report.json")
    reference = report(frozen)
    assert parent["read_only_capture_matches_native_bytes"]
    assert reference["parent_report_sha256"] == digest(capture / "report.json")
    assert len(parent["calls"]) == len(reference["calls"]) == 56
    cases = {c["capture_call"]: c for c in reference["calls"]}
    for number, call in enumerate(parent["calls"]):
        path = capture / call["arrays"]
        expected = cases[number]
        assert (
            digest(path) == call["arrays_sha256"] == expected["source_archive_sha256"]
        )
        with np.load(path, allow_pickle=False) as archive:
            source = archive["source_rows"]
        assert source.dtype == np.float32 and source.ndim == 2
        yield (
            dict(
                network="sana",
                operation="ffn_last",
                block=call["block"],
                step=number // 28,
                capture_call=number,
                source_archive_sha256=call["arrays_sha256"],
            ),
            source,
            expected,
        )


def ltx_sources(root, receiver, native_parent, frozen):
    parent = report(receiver)
    reference = report(frozen)
    assert reference["receiver_sha256"] == digest(receiver)
    assert len(parent["calls"]) == len(reference["calls"]) == 12
    native_hash = digest(native_parent / "report.json")
    captured = {}
    for capture in parent["captures"]:
        directory = root / capture["directory"]
        assert digest(directory / "report.json") == capture["report_sha256"]
        data = report(directory / "report.json")
        assert data["parent_report_sha256"] == native_hash
        for call in data["calls"]:
            captured[call["step"], call["block"], call["operation"]] = directory, call
    cases = {(c["step"], c["block"], c["operation"]): c for c in reference["calls"]}
    for previous in parent["calls"]:
        key = previous["step"], previous["block"], previous["operation"]
        directory, call = captured[key]
        path = directory / call["arrays"]
        assert (
            digest(path) == call["arrays_sha256"] == previous["source_archive_sha256"]
        )
        with np.load(path, allow_pickle=False) as archive:
            bits = archive["bf16_bits"]
        assert array_identity(bits) == call["bf16_bits_identity"]
        source = (bits.astype(np.uint32) << 16).view(np.float32)
        source = source.reshape(-1, source.shape[-1])
        yield (
            dict(
                network="ltx",
                operation=previous["operation"],
                block=previous["block"],
                step=previous["step"],
                source_archive_sha256=call["arrays_sha256"],
            ),
            source,
            cases[key],
        )
