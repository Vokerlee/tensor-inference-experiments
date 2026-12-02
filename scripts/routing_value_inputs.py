"""Audited frozen-block inputs for conditional routing-value experiments.

The integer adapter aggregates already saved FP32 observer energies with the
same Torch expression as the CPU observer reference. It does not execute a
receiving product, recompute labels or replay a modified neural-network graph.
"""

import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from campaign_source_audit import verify_source


ROOT = Path(__file__).resolve().parents[1]
MARGINS = (0.75, 0.9, 1, 1.25, 2)


def checked_report(directory, audit_path, kind):
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    audit = json.loads(audit_path.read_text())
    if (
        report["kind"] != kind
        or audit["status"] != "pass"
        or audit["campaign_report_sha256"] != digest(report_path)
        or audit["source_commit"] != report["experiments"]["commit"]
    ):
        raise ValueError("matching successful parent audit required")
    verify_source(report, ROOT)
    return report


def checked_arrays(directory, name, sha):
    relative = Path(name)
    path = (directory / relative).resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not path.is_relative_to(directory.resolve())
        or digest(path) != sha
    ):
        raise ValueError("unchanged contained evidence required")
    return path


def paired_inputs(directory, audit_path):
    directory = Path(directory)
    report = checked_report(directory, Path(audit_path), "paired-error-observer-probe")
    arrays = report["policy_arrays"]
    path = checked_arrays(directory, arrays["arrays"], arrays["arrays_sha256"])
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    lengths = [row["families"][0]["regions"] for row in report["operators"]]
    offsets = np.cumsum([0, *lengths])
    if (
        not lengths
        or any(n < 1 for n in lengths)
        or data["baseline_error_squared"].shape != (offsets[-1],)
        or len({row["mask"] for row in report["policies"]}) != len(report["policies"])
    ):
        raise ValueError("complete distinct policies and nonempty strata required")
    for first, last, operator in zip(offsets[:-1], offsets[1:], report["operators"]):
        for key in ("baseline", "candidate"):
            if not np.all(
                data[key + "_vectors"][first:last]
                == operator[key + "_vectors_per_region"]
            ):
                raise ValueError("stratum must have constant nominal dense work")
        if not np.all(data["wide"][first:last] == (not operator["narrow_control"])):
            raise ValueError("narrow/wide policy scope differs")
    return report, data, offsets


def common_energy(energy, inverse, regions, subtiles):
    """Use current CPU Torch FP32 aggregation; this is not GPU byte replay."""
    import torch

    if (
        energy.dtype != np.float32
        or inverse.ndim != 1
        or energy.shape != (len(inverse), regions * subtiles)
        or regions < 1
        or subtiles not in (1, 4)
        or not np.isfinite(energy).all()
        or not np.isfinite(inverse).all()
        or (energy < 0).any()
        or (inverse < 0).any()
    ):
        raise ValueError("finite nonnegative matching plane energies required")
    weighted = torch.from_numpy(energy) * torch.from_numpy(inverse).float()[:, None]
    return weighted.sum(0).reshape(subtiles, regions).sum(0).numpy()


def integer_inputs(directory, audit_path, parent_directory, parent):
    directory, parent_directory = Path(directory), Path(parent_directory)
    report = checked_report(
        directory, Path(audit_path), "integer-observer-gating-probe"
    )
    if report["parent_report_sha256"] != digest(parent_directory / "report.json"):
        raise ValueError("integer observer parent changed")
    if any(report[key] != parent[key] for key in ("checkpoint", "label_engine")):
        raise ValueError("integer observer model/label provenance differs")
    expected = [
        (op["operator"], family["family"], format)
        for op in parent["operators"]
        for family in op["families"]
        for format in report["formats"]
    ]
    if [(r["operator"], r["family"], r["format"]) for r in report["rows"]] != expected:
        raise ValueError("complete ordered integer observer records required")
    rows = {(r["operator"], r["family"], r["format"]): r for r in report["rows"]}
    estimates, sources = {}, []
    for operator in parent["operators"]:
        number = operator["operator"]
        for family in operator["families"]:
            name = family["family"]
            ip = checked_arrays(
                parent_directory,
                f"operator{number:03d}/" + family["arrays"],
                family["arrays_sha256"],
            )
            with np.load(ip, allow_pickle=False) as archive:
                inverse = archive["inverse_energy"].copy()
            for format in report["formats"]:
                row = rows[number, name, format]
                path = checked_arrays(directory, row["arrays"], row["arrays_sha256"])
                with np.load(path, allow_pickle=False) as archive:
                    energy = archive["energy"].copy()
                values = common_energy(
                    energy, inverse, family["regions"], family["subtiles"]
                )
                estimates[number, name, format] = values
                sources.append(
                    dict(
                        operator=number,
                        family=name,
                        format=format,
                        arrays=row["arrays"],
                        arrays_sha256=row["arrays_sha256"],
                        inverse_arrays=str(ip.relative_to(parent_directory.resolve())),
                        inverse_arrays_sha256=family["arrays_sha256"],
                    )
                )
    return report, estimates, sources
