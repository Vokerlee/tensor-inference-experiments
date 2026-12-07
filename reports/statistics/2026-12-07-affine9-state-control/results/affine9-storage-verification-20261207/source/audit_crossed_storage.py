"""Audit crossed source/state controls using the original sparse source kernels.

The crossed producer consumes a dense independent source oracle's products.
This audit instead reuses the original encoders/sparse-or-two-pass products,
then independently reconstructs stored states. It imports neither storage
producer codec nor observer. Extra products are offline verification only.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from bounded_bf16_parameters import Parameters
from bounded_projection_refinement import (
    EXTRA_POLICIES,
    POLICIES,
    identities,
    prepare_source,
    product,
    weight_bank,
)
from experiment_evidence import local_checkpoint, save_report, source_provenance
from partial_storage_audit import Audit
from probe_bounded_ltx_refinement import SOURCES as ORIGINAL_SOURCES, add_work

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "partial_storage_audit.py",
            "audit_bounded_ltx_refinement.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
            *ORIGINAL_SOURCES,
        )
    )
)


def replay_panel(x, groups, weight, bias, first, policy, storage, hashes, work):
    if policy not in (*POLICIES, *EXTRA_POLICIES):
        raise ValueError("a declared original source policy required")
    reference = (
        x.astype(np.float64) @ weight.astype(np.float64).T
        + bias.astype(np.float64)[None]
    )
    accumulated = np.zeros((len(x), 128), np.float32)
    for g, source in enumerate(groups):
        bank, scales = weight_bank(weight[:, g * 256 : (g + 1) * 256])
        weighted, integer, source_scaled, counts = product(
            source, bank, scales, policy=policy
        )
        if g == 0:
            accumulated[:] = weighted
        else:
            np.add(accumulated, weighted, out=accumulated)
        storage.consume(first, g, len(groups), weighted, accumulated)
        for key, value in (
            ("integer", integer),
            ("source_scaled", source_scaled),
            ("weight_scaled", weighted),
        ):
            hashes[key].update(np.ascontiguousarray(value).tobytes())
        add_work(work, counts)
    storage.finish_panel(first, bias)
    return accumulated + bias[None], reference, len(groups) * len(x) * 128


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    source = json.loads(args.source.read_text())
    assert (
        source["status"] == "complete"
        and source["full_predeclared_coverage"]
        and len(source["calls"]) == 12
    )
    storage = source["baseline_partial_storage"]
    policy = storage["source_policy"]
    assert storage["enabled"] and policy in (*POLICIES, *EXTRA_POLICIES)
    for name, sha in source["source_sha256"].items():
        payload = subprocess.check_output(
            ["git", "show", source["experiments"]["commit"] + ":scripts/" + name],
            cwd=ROOT,
        )
        assert hashlib.sha256(payload).hexdigest() == sha
    parent_path = ROOT / source["parent_report"]
    assert digest(parent_path) == source["parent_report_sha256"]
    parent = json.loads(parent_path.read_text())
    capture_path = ROOT / parent["capture_report"]
    assert digest(capture_path) == parent["capture_report_sha256"]
    capture = json.loads(capture_path.read_text())
    reader = Parameters(
        local_checkpoint(parent["repository"], parent["revision"]) / "transformer",
        index_sha256=capture["checkpoint_files_sha256"][
            "transformer/diffusion_pytorch_model.safetensors.index.json"
        ],
    )
    key = lambda c: tuple(c[k] for k in ("block", "operation", "step"))
    cases_by_key = {key(c): c for c in storage["calls"]}
    assert len(cases_by_key) == 12
    checks = []
    for record in parent["weights"]:
        name = record["checkpoint_key"]
        metadata = next(w for w in capture["weights"] if w["checkpoint_key"] == name)
        tensor = reader.tensor(name, shape=metadata["shape"])
        bias_tensor = reader.tensor(metadata["bias_key"], shape=(4096,))
        cases = []
        for call in parent["calls"]:
            if call["checkpoint_key"] != name:
                continue
            path = capture_path.parent / call["arrays"]
            assert digest(path) == call["arrays_sha256"]
            with np.load(path, allow_pickle=False) as data:
                x, native, gate = (
                    data["source_rows"],
                    data["native_projection_rows"],
                    data["gate_rows"],
                )
            assert array_identity(x) == call["source_identity"]
            groups = prepare_source(x, affine9=True)
            assert (
                identities(groups, policy) == call["source_policy_identities"][policy]
            )
            cases.append(
                dict(
                    call=call,
                    x=x,
                    native=native,
                    gate=gate,
                    groups=groups,
                    storage=Audit(cases_by_key[key(call)]["cases"], native.shape),
                    output=np.empty_like(native),
                    reference=np.empty(native.shape, np.float64),
                    hashes={
                        k: hashlib.sha256()
                        for k in ("integer", "source_scaled", "weight_scaled")
                    },
                    work={},
                    integer_words=0,
                )
            )
        assert len(cases) == 2
        full_hash = hashlib.sha256()
        bank_hashes = {k: hashlib.sha256() for k in ("codes", "steps")}
        for index, first in enumerate(range(0, 4096, 128)):
            weight, whash = reader.rows(tensor, first, 128)
            bias, bhash = reader.rows(bias_tensor, first, 128)
            assert record["payload_blocks"][index] == dict(
                first=first, weight_bf16_sha256=whash, bias_bf16_sha256=bhash
            )
            full_hash.update(memoryview(weight).cast("B"))
            for g in range(weight.shape[1] // 256):
                bank, steps = weight_bank(weight[:, g * 256 : (g + 1) * 256])
                bank_hashes["codes"].update(np.ascontiguousarray(bank[0]).tobytes())
                bank_hashes["steps"].update(steps.tobytes())
            for case in cases:
                output, reference, words = replay_panel(
                    case["x"],
                    case["groups"],
                    weight,
                    bias,
                    first,
                    policy,
                    case["storage"],
                    case["hashes"],
                    case["work"],
                )
                case["output"][:, first : first + 128] = output
                case["reference"][:, first : first + 128] = reference
                case["integer_words"] += words
        assert full_hash.hexdigest() == record["native_weight_identity"]["sha256"]
        assert {k: h.hexdigest() for k, h in bank_hashes.items()} == record[
            "prepared_bank_chain"
        ]
        for case in cases:
            expected = next(c for c in case["call"]["cases"] if c["name"] == policy)
            assert array_identity(case["output"]) == expected["output_identity"]
            assert {k: h.hexdigest() for k, h in case["hashes"].items()} == expected[
                "product_chain"
            ]
            assert case["work"] == expected["work"]
            verified = case["storage"].finish(
                case["output"], case["reference"], case["native"], case["gate"]
            )
            checks.append(
                dict(
                    **{k: case["call"][k] for k in ("block", "operation", "step")},
                    source_policy_outputs_chains_work_match=True,
                    integer_words_checked=case["integer_words"],
                    **verified
                )
            )
    assert "torch" not in sys.modules
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        source_policy=policy,
        calls=checks,
        whole_weight_hashes_verified=6,
        limits=[
            "Original source kernels differ from crossed producer dense products; independent storage reconstruction imports no producer codec.",
            "Same twelve local four-row projections, no full-task or physical energy/time claim.",
        ]
    )
    save_report(output / "report.json", result)
    print(json.dumps(dict(status="complete", source_policy=policy, calls=len(checks))))


if __name__ == "__main__":
    main()
