"""Reject eight actual corruptions of complete coarse-choice evidence."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from audit_coarse_choice_laws import AuditError, audit_payload, load_payload


def corrupt(payload: dict, fault: str) -> str:
    if fault == "missing-case":
        payload["cases"].pop()
        return "last complete case"
    if fault == "changed-domain":
        payload["cases"][0]["mode"] = "FULL"
        return "cases[0].mode"
    if fault == "missing-source":
        payload["profiles"].pop(0)
        return "first source profile"
    if fault == "wrong-fine-error":
        payload["profiles"][0][2] += 1
        return "profiles[0].fine_doubled"
    if fault == "illegal-coarse-code":
        payload["profiles"][0][4][0] += 1
        return "profiles[0].coarse_argmin[0]"
    if fault == "wrong-coarse-error":
        payload["profiles"][0][3] += 1
        return "profiles[0].coarse_doubled"
    if fault == "flipped-prediction":
        payload["cases"][0]["predicted_safe"] = not payload["cases"][0]["predicted_safe"]
        return "cases[0].predicted_safe"
    if fault == "clipped-unbounded-witness":
        case = next(case for case in payload["cases"] if case["row"] == [3, 1]
                    and case["context"] == "BOUND" and case["mode"] == "UNBOUNDED")
        profile = next(row for row in payload["profiles"]
                       if row[0] == case["index"] and row[1] == [1, 1])
        profile[3], profile[4] = -8, [0, 0]
        return "BOUND (3,1)/(1,1) legal but suboptimal all-zero coarse witness"
    raise ValueError("unknown evidence corruption")


def check(directory: Path, protocol_sha256: str) -> dict:
    payload = load_payload(directory)
    baseline = audit_payload(payload, protocol_sha256)
    controls = []
    for fault in ("missing-case", "changed-domain", "missing-source", "wrong-fine-error",
                  "illegal-coarse-code", "wrong-coarse-error", "flipped-prediction",
                  "clipped-unbounded-witness"):
        damaged = deepcopy(payload)
        target = corrupt(damaged, fault)
        try:
            audit_payload(damaged, protocol_sha256)
        except AuditError as error:
            controls.append({"fault": fault, "target": target,
                             "rejected": True, "reason": str(error)})
        else:
            raise AssertionError("corrupted evidence accepted: " + fault)
        del damaged
    result = {"status": "PASS", "baseline": baseline,
              "damage_controls": controls, "rejected": len(controls),
              "scope": "actual independent-auditor calls on modified evidence"}
    (directory / "controls.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.protocol_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
