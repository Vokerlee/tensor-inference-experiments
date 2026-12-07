"""Independent dense decoded-W8 reference for the LTX error-factor ablation.

Uses one full-K N128 panel and an independently decoded weight grid instead of
grouped source/integer products. Scalar equations do not import the producer's
factor helper. Additional products are offline verification only.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_bounded_ltx_refinement import finish, panel, state
from bounded_bf16_parameters import Parameters
from experiment_evidence import local_checkpoint, save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "audit_ltx_error_factors.py",
    "array_evidence_audit.py",
    "audit_bounded_ltx_refinement.py",
    "bounded_bf16_parameters.py",
    "experiment_evidence.py",
)


def metrics(actual, decoded_reference, native_reference, gate):
    remainder = actual.astype(np.float64) - decoded_reference
    weight = decoded_reference - native_reference
    total = actual.astype(np.float64) - native_reference
    return {
        name: {
            "total_sse": float(np.einsum("ij,ij->", t, t)),
            "weight_sse": float(np.einsum("ij,ij->", w, w)),
            "remainder_sse": float(np.einsum("ij,ij->", r, r)),
            "twice_inner_product": float(2 * np.einsum("ij,ij->", r, w)),
        }
        for name, r, w, t in (
            ("unweighted", remainder, weight, total),
            ("fixed_gate", remainder * gate, weight * gate, total * gate),
        )
    }


def decode(weight):
    decoded = np.empty(weight.shape, np.float64)
    for first in range(0, weight.shape[1], 256):
        native = weight[:, first : first + 256]
        maximum = np.max(np.abs(native), axis=1).astype(np.float64)
        exact = np.where(maximum > 0, maximum / 127, 1)
        steps = exact.astype(np.float32)
        steps = np.where(
            steps.astype(np.float64) < exact,
            np.nextafter(steps, np.float32(np.inf)),
            steps,
        )
        codes = np.rint(native / steps[:, None]).astype(np.int16)
        assert np.max(np.abs(codes), initial=0) <= 127
        decoded[:, first : first + 256] = (
            codes.astype(np.float64) * steps.astype(np.float64)[:, None]
        )
    return decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and source["full_predeclared_coverage"]
    assert len(source["calls"]) == 12 and not source["experiments"]["dirty"]
    for name, sha in source["source_sha256"].items():
        assert (
            hashlib.sha256(
                subprocess.check_output(
                    [
                        "git",
                        "show",
                        source["experiments"]["commit"] + ":scripts/" + name,
                    ],
                    cwd=ROOT,
                )
            ).hexdigest()
            == sha
        )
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
    checked = []
    maximum_difference = 0.0
    for record in parent["weights"]:
        key = record["checkpoint_key"]
        metadata = next(w for w in capture["weights"] if w["checkpoint_key"] == key)
        tensor = reader.tensor(key, shape=metadata["shape"])
        bias_tensor = reader.tensor(metadata["bias_key"], shape=(4096,))
        cases = [
            state(c, capture_path.parent)
            for c in parent["calls"]
            if c["checkpoint_key"] == key
        ]
        assert len(cases) == 2
        references = [np.empty(c["native"].shape, np.float64) for c in cases]
        full_hash = hashlib.sha256()
        for first in range(0, 4096, 128):
            weight, _ = reader.rows(tensor, first, 128)
            bias, _ = reader.rows(bias_tensor, first, 128)
            full_hash.update(memoryview(weight).cast("B"))
            decoded = decode(weight)
            for case, reference in zip(cases, references, strict=True):
                panel(case, weight, bias, first, None)
                reference[:, first : first + 128] = (
                    case["x"].astype(np.float64) @ decoded.T
                    + bias.astype(np.float64)[None]
                )
            del decoded
        assert full_hash.hexdigest() == record["native_weight_identity"]["sha256"]
        for case, reference in zip(cases, references, strict=True):
            audit = finish(case)
            saved = next(
                c
                for c in source["calls"]
                if all(c[k] == case["call"][k] for k in ("operation", "block", "step"))
            )
            measurements = {}
            for mode, value in case["outputs"].items():
                measured = metrics(
                    value, reference, case["reference"], case["gate"].astype(np.float64)
                )
                for kind, values in measured.items():
                    for field, observed in values.items():
                        expected = saved["factors"][mode][kind]["pooled"][field]
                        np.testing.assert_allclose(
                            observed,
                            expected,
                            rtol=1e-10,
                            atol=1e-9,
                            err_msg=f"{mode}/{kind}/{field}",
                        )
                        maximum_difference = max(
                            maximum_difference, abs(observed - expected)
                        )
                measurements[mode] = measured
            checked.append(
                dict(
                    **audit,
                    factors=measurements,
                    dense_weight_reference_identity=array_identity(reference),
                    grouped_reference_hash_matches=array_identity(reference)
                    == saved["weight_reference_identity"],
                )
            )
    assert len(checked) == 12 and "torch" not in sys.modules
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        calls=checked,
        maximum_scalar_absolute_difference=maximum_difference,
        scalar_rtol=1e-10,
        scalar_atol=1e-9,
        output_words_checked=sum(c["output_words_checked"] for c in checked),
        integer_words_checked=sum(c["integer_words_checked"] for c in checked),
        limitations=[
            "Independent dense decoded-W8 reference and scalar equations; shares the previously independent output oracle and bounded file reader.",
            "Dense and grouped FP64 references can differ in summation roundoff; hashes are recorded, not required to match.",
            "No extra products are runtime selection work; no full neural or hardware execution.",
        ],
    )
    save_report(output / "report.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "maximum_scalar_absolute_difference",
                    "output_words_checked",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
