"""Independent files, labels, logits and selection-inventory audit.

No Torch, timm or policy producer is imported. This checks recorded numerical
outputs and masks; model execution and source-level decisions are inherited,
not reconstructed from logits. Original input/checkpoint hashes are checked.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_code_budget_weights import audit_weights
from audit_grn_storage import audit_case as audit_grn_case
from audit_holdout import check as check_holdout
from audit_integer_precision_family import family_states
from campaign_source_audit import verify_source
from experiment_evidence import (
    complete_report,
    local_checkpoint,
    save_report,
    source_provenance,
)
from projection_probe_data import arrays

ROOT = Path(__file__).resolve().parents[1]
# Imagenette WNIDs in the ImageNet-1K class order used by the pinned model.
TARGETS = {
    "n01440764": 0,
    "n02102040": 217,
    "n02979186": 482,
    "n03000684": 491,
    "n03028079": 497,
    "n03394916": 566,
    "n03417042": 569,
    "n03425413": 571,
    "n03445777": 574,
    "n03888257": 701,
}


def require(value, message):
    if not value:
        raise ValueError(message)


def decode_mask(value, count):
    require(
        value.dtype == np.uint8 and value.ndim == 1 and value.size == (count + 7) // 8,
        "selection mask geometry changed",
    )
    bits = np.unpackbits(value, bitorder="little")
    require(not bits[count:].any(), "nonzero mask padding")
    return bits[:count].astype(bool)


def metric_check(logits, targets, record, reference, *, legacy_norm=False):
    pred = logits.argmax(-1)
    require(
        record["samples"] == len(targets)
        and record["top1_correct"] == int(np.count_nonzero(pred == targets))
        and record["predictions"] == pred.tolist(),
        "label metric differs",
    )
    difference = logits.astype(np.float64) - reference.astype(np.float64)
    fields = {
        "top1_reference_agreement": int(np.count_nonzero(pred == reference.argmax(-1))),
        "logit_rmse": math.sqrt(float(np.square(difference).sum()) / difference.size),
        "logit_relative_l2": math.sqrt(
            float(np.square(difference).sum())
            / float(np.square(reference.astype(np.float64)).sum())
        ),
    }
    corrected = fields["logit_relative_l2"]
    if legacy_norm:
        # Preserve the old reports, explicitly audit their FP32 denominator,
        # and emit a corrected FP64 metric alongside it. Do not silently relax
        # comparison tolerances or rewrite model-run provenance.
        denominator = float(np.linalg.norm(reference))
        require(math.isfinite(denominator) and denominator > 0, "invalid legacy norm")
        fields["logit_relative_l2"] = (
            math.sqrt(float(np.square(difference).sum())) / denominator
        )
    for key, value in fields.items():
        require(
            math.isclose(record[key], value, rel_tol=1e-12, abs_tol=1e-14),
            "logit metric differs: " + key,
        )
    return corrected


def run(args):
    evidence = complete_report(args.evidence)
    legacy_norm = evidence.get("metric_arithmetic") != "float64-logit-norms-v1"
    verify_source(evidence, ROOT)
    holdout = check_holdout(evidence, args.evidence.parent)
    checkpoint = evidence["checkpoint"]
    local = local_checkpoint(checkpoint["repository"], checkpoint["revision"])
    for name, expected in checkpoint["files_sha256"].items():
        require(digest(local / name) == expected, "checkpoint differs")
    weight_audit = audit_weights(evidence, args.evidence, local)
    manifest = evidence["dataset"]["manifest"]
    cache = Path.home() / ".cache/tensor-inference-experiments/datasets"
    for item in manifest:
        relative = Path(item["path"])
        require(
            not relative.is_absolute() and ".." not in relative.parts,
            "image path escapes dataset",
        )
        require(digest(cache / relative) == item["sha256"], "source image differs")
        require(
            item["target"] == TARGETS[relative.parent.name],
            "ImageNet target differs from WNID",
        )
    targets = np.array([v["target"] for v in manifest], dtype=np.int64)
    records = {c["case"]: c for c in evidence["cases"]}
    require(
        len(records) == len(evidence["cases"]) and "original" in records,
        "case inventory differs",
    )
    decoded = {name: arrays(args.evidence, c) for name, c in records.items()}
    original = decoded["original"]["logits"]
    require(original.shape == (len(targets), 1000), "native logits shape differs")
    inventory = {}
    for name, record in records.items():
        require(record["status"] == "complete", "case incomplete")
        data = decoded[name]
        logits = data["logits"]
        require(
            logits.dtype == np.float32
            and logits.shape == original.shape
            and np.isfinite(logits).all(),
            "invalid logits",
        )
        require(
            np.array_equal(data["targets"], targets)
            and array_identity(logits) == record["logits_identity"],
            "target/logit identity differs",
        )
        native_relative = metric_check(
            logits, targets, record["vs_native"], original, legacy_norm=legacy_norm
        )
        if record["vs_fine8"] is not None:
            metric_check(
                logits,
                targets,
                record["vs_fine8"],
                decoded["fine8"]["logits"],
                legacy_norm=legacy_norm,
            )
        if record.get("vs_weights8") is not None:
            metric_check(
                logits,
                targets,
                record["vs_weights8"],
                decoded["weights8"]["logits"],
                legacy_norm=legacy_norm,
            )
        keys = {"targets", "logits"} | audit_grn_case(record, data, evidence)
        coarse_macs = 0
        for index, call in enumerate(record["calls"]):
            rows, k, n = call["rows"], call["K"], call["N"]
            groups = (k + 255) // 256
            require(
                call["groups"] == rows * groups and call["source_values"] == rows * k,
                "call geometry differs",
            )
            masks = []
            for kind in ("coarse", "prune"):
                key = f"{kind}_{index:05d}"
                keys.add(key)
                mask = decode_mask(data[key], rows * groups).reshape(rows, groups)
                require(
                    int(mask.sum()) == call[kind + "_groups"],
                    "recorded selection count differs",
                )
                masks.append(mask)
            require(
                not (masks[0] & masks[1]).any(), "two actions selected for one group"
            )
            if "coarse6_groups" in call:
                key = f"coarse6_{index:05d}"
                keys.add(key)
                six = decode_mask(data[key], rows * groups).reshape(rows, groups)
                require(
                    not (six & ~masks[0]).any()
                    and int(six.sum()) == call["coarse6_groups"]
                    and int((six * np.minimum(256, k - 256 * np.arange(groups))).sum())
                    == call["coarse6_logical_reduction_values"],
                    "six-bit inventory differs",
                )
                if f"budget_family_{index:05d}" in data:
                    keys.add(f"budget_family_{index:05d}")
                    family_states(
                        call,
                        {
                            kind: data[f"{kind}_{index:05d}"]
                            for kind in ("coarse", "prune", "coarse6", "budget_family")
                        },
                    )
            useful = int(
                (masks[0] * np.minimum(256, k - 256 * np.arange(groups))).sum()
            )
            require(
                useful == call["coarse_logical_reduction_values"]
                and useful * n == call["coarse_logical_macs"],
                "coarse MAC count differs",
            )
            require(rows * k * n == call["logical_macs"], "logical MAC count differs")
            coarse_macs += useful * n
            require(
                0
                <= call["fine_zero_values"]
                <= call["selected_zero_values"]
                <= rows * k,
                "zero count outside domain",
            )
        require(set(data) == keys, "array inventory differs")
        for key, value in record["totals"].items():
            actual = sum(
                (
                    (c["fp64_diagnostic_poststore_budget_violations"] or 0)
                    if key == "poststore_budget_violations"
                    else c[key]
                )
                for c in record["calls"]
            )
            require(actual == value, "case total differs: " + key)
        inventory[name] = {
            "logit_relative_l2_vs_native_float64": native_relative,
            "calls": len(record["calls"]),
            "coarse_logical_macs": coarse_macs,
            "poststore_diagnostic_violations": record["totals"][
                "poststore_budget_violations"
            ],
        }
    geometry = None
    if args.geometry:
        import json

        meta = json.loads(args.geometry.read_text())
        require(
            meta["image_size"]
            == evidence["dataset"]["preprocessing"]["input_size"][-1],
            "geometry image size differs",
        )
        eligible = sum(
            row["macs"]
            for row in meta["matrix_shapes"]
            if row["name"] in evidence["eligible_layers"]
        )
        total = meta["geometry"]["matrix_and_conv_macs"]
        for name, c in records.items():
            if name not in ("original", "weights8"):
                require(
                    c["totals"]["logical_macs"] == eligible * len(targets),
                    "eligible MAC coverage differs",
                )
            inventory[name]["coarse_share_whole_model_logical_macs"] = inventory[name][
                "coarse_logical_macs"
            ] / (total * len(targets))
        geometry = {
            "sha256": digest(args.geometry),
            "eligible_macs_per_input": eligible,
            "whole_model_macs_per_input": total,
            "eligible_share": eligible / total,
        }
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "complete",
        **source_provenance(
            ROOT,
            (
                "audit_cpu_code_budget_vision.py",
                "audit_code_budget_weights.py",
                "audit_grn_storage.py",
                "audit_holdout.py",
                "audit_packet_source.py",
                "audit_integer_precision_family.py",
                "array_evidence_audit.py",
                "campaign_source_audit.py",
                "experiment_evidence.py",
                "projection_probe_data.py",
            ),
        ),
        "scope": __doc__,
        "evidence_sha256": digest(args.evidence / "report.json"),
        "samples": len(targets),
        "heldout_disjointness": holdout,
        "cases": inventory,
        "geometry": geometry,
        "weight_audit": weight_audit,
        "legacy_fp32_reference_norm_in_original_reports": legacy_norm,
        "inherited": [
            "Model execution and current source operand values",
            "Actual spatial GRN norms and local error diagnostics; saved state and inventory are checked separately",
            "Fine source codes and summary construction outside saved raw rows; family decisions are independently checked against all saved summaries",
            "Recorded zero counts and diagnostic source-error ratios beyond their domain checks",
        ],
        "limitations": [
            "Logits and masks alone do not certify every intermediate source decision",
            "Coarse MAC share is logical coverage, not measured speed or energy",
        ],
    }
    save_report(args.output / "report.json", report)
    print(
        "Audited",
        len(targets),
        "images,",
        len(records),
        "cases, geometry",
        geometry,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
