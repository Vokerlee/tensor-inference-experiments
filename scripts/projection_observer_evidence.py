"""Shared input-chain checks for native-row projection observer experiments.

This module validates report identity and call coverage. It does not import
quantizers, norm producers or risk calculations and does not certify their math.
"""

from array_evidence_audit import digest
from experiment_evidence import complete_report


TOLERANCES = (0.01, 0.02, 0.05, 0.1)


def indexed_calls(report):
    result = {}
    for entry in report["calls"]:
        key, step = entry["checkpoint_key"], entry["step"]
        if (
            not isinstance(key, str)
            or not key
            or not isinstance(step, int)
            or isinstance(step, bool)
            or step < 0
            or (key, step) in result
        ):
            raise ValueError(
                "unique named projection calls with nonnegative steps required"
            )
        result[key, step] = entry
    if not result:
        raise ValueError("nonempty projection call inventory required")
    return result


def require_parents(report, **directories):
    for name, directory in directories.items():
        complete_report(directory)
        if report[name + "_report_sha256"] != digest(directory / "report.json"):
            raise ValueError(f"changed {name} parent report")


def native_inputs(capture_root, probe_root, audit_root):
    capture = complete_report(capture_root)
    probe = complete_report(probe_root)
    audit = complete_report(audit_root)
    if capture.get("native_repeat_matches_bytes") is not True:
        raise ValueError("byte-checked native repeat required")
    require_parents(probe, capture=capture_root)
    require_parents(audit, capture=capture_root, probe=probe_root)
    if set(indexed_calls(capture)) != set(indexed_calls(probe)):
        raise ValueError("capture and probe call inventories differ")
    keys = [entry["checkpoint_key"] for entry in probe["weights"]]
    if len(set(keys)) != len(keys) or set(keys) != {
        key for key, _ in indexed_calls(probe)
    }:
        raise ValueError("fixed-weight inventory differs from projection calls")
    if any(
        probe["settings"][key] != size
        for key, size in (("k_group", 256), ("n_panel", 128))
    ):
        raise ValueError("observer references require K256/N128 metadata")
    return capture, probe
