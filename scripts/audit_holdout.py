"""Bind declared holdouts to complete parent manifests without model imports."""

from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import complete_report


def check(evidence, results_root):
    reference = evidence["dataset"].get("disjoint_from")
    if reference is None:
        return None
    name = reference["campaign"]
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("holdout parent must be one campaign name")
    directory = Path(results_root) / name
    parent = complete_report(directory)
    if digest(directory / "report.json") != reference["report_sha256"]:
        raise ValueError("holdout parent identity differs")
    previous, current = parent["dataset"]["manifest"], evidence["dataset"]["manifest"]
    if len(previous) != reference["reference_images"]:
        raise ValueError("holdout parent image count differs")
    fields = {
        "paths": lambda x: x["path"],
        "file_hashes": lambda x: x["sha256"],
        "processed_hashes": lambda x: x["processed_identity"]["sha256"],
    }
    overlap = {
        name: len({field(x) for x in previous} & {field(x) for x in current})
        for name, field in fields.items()
    }
    if (
        any(overlap.values())
        or reference["overlap_paths_or_file_hashes"] != 0
        or reference["overlap_processed_hashes"] != 0
    ):
        raise ValueError("holdout overlaps its declared parent")
    return {
        "parent_report_sha256": reference["report_sha256"],
        "parent_images": len(previous),
        "heldout_images": len(current),
        "overlap_counts": overlap,
        "heldout_unique_counts": {
            name: len({field(x) for x in current}) for name, field in fields.items()
        },
    }
