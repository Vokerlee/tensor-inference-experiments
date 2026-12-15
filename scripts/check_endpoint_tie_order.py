"""Exercise eight evidence-corruption controls against the independent auditor."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from audit_endpoint_tie_order import AuditError, audit_payload, load_payload


def scalar_at(payload: dict, word: int) -> list:
    return next(row for row in payload["scalars"][0]["records"] if row[0] == word)


def corrupt(payload: dict, fault: str) -> str:
    if fault == "missing-scalar-word":
        payload["scalars"][0]["records"].pop(1)
        return "scalars[0].records[1]"
    if fault == "wrong-nearest-code":
        scalar_at(payload, 0x3FC0)[2] = 2
        return "coherent precision3 maximum fine code"
    if fault == "wrong-endpoint-tie":
        scalar_at(payload, 0x3FA0)[2] = 2
        return "coherent precision3 upper tie fine code"
    if fault == "wrong-cell-endpoint":
        payload["scalars"][0]["cells"][1]["lower"] += 32
        return "scalars[0].cells[1].lower"
    if fault == "missing-case":
        payload["cases"].pop()
        return "last complete universal case"
    if fault == "altered-receiver":
        payload["cases"][0]["numerator"][0][0] += 1
        return "cases[0].numerator[0][0]"
    if fault == "flipped-safety":
        payload["cases"][0]["predicted_safe"] = not payload["cases"][0]["predicted_safe"]
        return "cases[0].predicted_safe"
    if fault == "changed-minimum":
        payload["minima"][0][4] = str(int(payload["minima"][0][4]) + 1)
        return "minima[0].contrast"
    raise ValueError("unknown corruption control")


def check(directory: Path, protocol_sha256: str) -> dict:
    payload = load_payload(directory)
    baseline = audit_payload(payload, protocol_sha256)
    controls = []
    faults = ("missing-scalar-word", "wrong-nearest-code", "wrong-endpoint-tie",
              "wrong-cell-endpoint", "missing-case", "altered-receiver",
              "flipped-safety", "changed-minimum")
    for fault in faults:
        damaged = deepcopy(payload)
        target = corrupt(damaged, fault)
        try:
            audit_payload(damaged, protocol_sha256)
        except AuditError as error:
            controls.append({"fault": fault, "target": target,
                             "rejected": True, "reason": str(error)})
        else:
            raise AssertionError("corrupted evidence was accepted: " + fault)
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
