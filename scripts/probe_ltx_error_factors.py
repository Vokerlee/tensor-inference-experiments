"""Bounded offline ablation of fixed W8 error versus activation/rounding error.

Replays every source and output against the independent dense oracle before
measuring factors. Extra FP64 products never belong to the runtime controller.
Only scalar statistics and array hashes are saved, not additional tensors.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_bounded_ltx_refinement import MODES, containing, finish, panel, state
from bounded_bf16_parameters import Parameters
from experiment_evidence import local_checkpoint, save_report, source_provenance
from projection_error_factors import decompose

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_ltx_error_factors.py",
    "projection_error_factors.py",
    "audit_bounded_ltx_refinement.py",
    "bounded_bf16_parameters.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def weight_reference_panel(source, weight, bias):
    """FP64 grouped reference with native source and the SAME prepared W8 grid.

    Each group's integer product is multiplied by its FP32 weight step in FP64;
    K groups are added in ascending order, then native BF16 bias is added. This
    defines an operational reference, not exact real or GPU arithmetic.
    """
    if source.ndim != 2 or weight.shape != (128, source.shape[1]):
        raise ValueError("a 128-output panel matching the source is required")
    if source.shape[1] % 256 or bias.shape != (128,):
        raise ValueError("full K256 groups and 128 bias values required")
    result = np.zeros((source.shape[0], 128), np.float64)
    for first in range(0, source.shape[1], 256):
        native = weight[:, first : first + 256]
        steps = containing(np.abs(native).max(-1), 127)
        qweight = np.rint(native / steps[:, None]).astype(np.int8)
        product = (
            source[:, first : first + 256].astype(np.float64)
            @ qweight.astype(np.float64).T
        )
        result += product * steps.astype(np.float64)[None]
    return result + bias.astype(np.float64)[None]


def validate_parent(path):
    record = json.loads(path.read_text())
    if not (
        record["status"] == "complete"
        and record["full_predeclared_coverage"]
        and len(record["calls"]) == 12
        and len(record["weights"]) == 6
        and not record["experiments"]["dirty"]
        and record["extra_policies"] == ["uniform-affine9-unsigned"]
    ):
        raise ValueError("complete clean-source six-policy parent required")
    capture_path = ROOT / record["capture_report"]
    assert digest(capture_path) == record["capture_report_sha256"]
    capture = json.loads(capture_path.read_text())
    for field in ("weight_provenance", "source_provenance", "comparison_report"):
        assert digest(ROOT / record[field]) == record[field + "_sha256"]
    identity = record["weight_capture_identity"]
    archived = ROOT / identity["path"]
    assert digest(archived) == identity["file_sha256"]
    payload = gzip.decompress(archived.read_bytes())
    assert hashlib.sha256(payload).hexdigest() == identity["payload_sha256"]
    old_capture = json.loads(payload)
    for field in identity["identical_data_fields"]:
        assert old_capture[field] == capture[field]
    return record, capture, capture_path.parent


def pool(calls):
    result = {}
    for operation in sorted({c["operation"] for c in calls}):
        selected = [c for c in calls if c["operation"] == operation]
        result[operation] = {}
        for mode in MODES:
            result[operation][mode] = {}
            for kind in ("unweighted", "fixed_gate"):
                rows = [c["factors"][mode][kind]["pooled"] for c in selected]
                total = {
                    key: sum(r[key] for r in rows)
                    for key in (
                        "total_sse",
                        "remainder_sse",
                        "weight_sse",
                        "twice_inner_product",
                        "identity_residual",
                        "identity_tolerance",
                    )
                }
                norm = (total["remainder_sse"] * total["weight_sse"]) ** 0.5
                total["cosine"] = (
                    total["twice_inner_product"] / (2 * norm) if norm else None
                )
                result[operation][mode][kind] = total
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent, capture, capture_root = validate_parent(args.source)
    reader = Parameters(
        local_checkpoint(parent["repository"], parent["revision"]) / "transformer",
        index_sha256=capture["checkpoint_files_sha256"][
            "transformer/diffusion_pytorch_model.safetensors.index.json"
        ],
    )
    calls = []
    for record in parent["weights"]:
        key = record["checkpoint_key"]
        metadata = next(w for w in capture["weights"] if w["checkpoint_key"] == key)
        tensor = reader.tensor(key, shape=metadata["shape"])
        bias_tensor = reader.tensor(metadata["bias_key"], shape=(4096,))
        cases = [
            state(c, capture_root)
            for c in parent["calls"]
            if c["checkpoint_key"] == key
        ]
        assert len(cases) == 2
        references = [np.empty(c["native"].shape, np.float64) for c in cases]
        full_hash = hashlib.sha256()
        bank_hashes = {k: hashlib.sha256() for k in ("codes", "steps")}
        for i, first in enumerate(range(0, 4096, 128)):
            values, raw_hash = reader.rows(tensor, first, 128)
            bias, bias_hash = reader.rows(bias_tensor, first, 128)
            assert record["payload_blocks"][i] == dict(
                first=first, weight_bf16_sha256=raw_hash, bias_bf16_sha256=bias_hash
            )
            full_hash.update(memoryview(values).cast("B"))
            for j, observed in enumerate(cases):
                panel(observed, values, bias, first, bank_hashes if j == 0 else None)
                references[j][:, first : first + 128] = weight_reference_panel(
                    observed["x"], values, bias
                )
        assert full_hash.hexdigest() == record["native_weight_identity"]["sha256"]
        assert {k: h.hexdigest() for k, h in bank_hashes.items()} == record[
            "prepared_bank_chain"
        ]
        for observed, reference in zip(cases, references, strict=True):
            checked = finish(observed)
            factors = {
                mode: decompose(
                    observed["outputs"][mode],
                    reference,
                    observed["reference"],
                    observed["gate"],
                )
                for mode in MODES
            }
            for case in observed["call"]["cases"]:
                value = factors[case["name"]]
                np.testing.assert_allclose(
                    value["unweighted"]["pooled"]["total_sse"],
                    case["pre_store"]["sum_squared_error"],
                    rtol=1e-12,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    value["fixed_gate"]["pooled"]["total_sse"],
                    case["pre_store"]["fixed_gate_weighted_squared_error"],
                    rtol=1e-12,
                    atol=1e-12,
                )
            calls.append(
                dict(
                    **checked,
                    checkpoint_key=key,
                    weight_reference_identity=array_identity(reference),
                    native_reference_identity=array_identity(observed["reference"]),
                    gate_identity=array_identity(observed["gate"]),
                    factors=factors,
                )
            )
    assert "torch" not in sys.modules
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="complete",
        **provenance,
        parent_report=str(args.source),
        parent_report_sha256=digest(args.source),
        full_predeclared_coverage=True,
        calls=calls,
        pooled=pool(calls),
        whole_weight_hashes_verified=6,
        payload_bytes_read=reader.payload_bytes_read,
        peak_payload_block_bytes=reader.peak_payload_block_bytes,
        output_words_checked=sum(c["output_words_checked"] for c in calls),
        integer_words_checked=sum(c["integer_words_checked"] for c in calls),
        limitations=[
            "Native and fixed-W8 references are specified FP64 computations, not exact real arithmetic or the GPU summation order.",
            "Remainder error includes activation quantization AND FP32 scale, accumulation and bias rounding.",
            "Extra receiving products are offline ablations, never runtime precision decisions.",
            "Four sampled rows per call; captured gates fixed, no changed residual or downstream neural trajectory.",
            "No hardware cycle, energy, full-call traffic or model-quality claim.",
        ],
    )
    save_report(output / "report.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("status", "output_words_checked", "integer_words_checked")
            }
        )
    )


if __name__ == "__main__":
    main()
