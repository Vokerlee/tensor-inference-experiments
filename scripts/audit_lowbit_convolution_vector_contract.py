"""Independently verify the matched tiles using closed-form dyadic oracles."""

import argparse
import copy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/lowbit-convolution-vector-contract-20261216/protocol.json"
DIGEST = "75f8b1300bbc0dd12f6b8cf146bab185f6d88d43283ccc5c9e1a6a0f514f3ce9"


def twice(row, gain):
    return tuple(gain * value for value in row) * 2


def oracle(case):
    lam, mu = F(case["lambda"]), F(case["mu"])
    gain = 1 + 2 * mu
    exact = twice((F(9, 16) + F(79, 64) * lam, F(79, 64) + F(9, 16) * lam), gain)
    if case["format"] == "e2m1":
        direct = twice((F(1, 2) + lam, 1 + lam / 2), gain)
        transform = twice((F(3, 4) + F(3, 2) * lam, F(5, 4) + lam), gain)
        operand = (-2, 4, 1, 1)
    else:
        assert case["format"] == "symmetric-int4"
        direct = twice((1 + lam, 1 + lam), gain)
        transform = twice((F(1, 2) + 2 * lam, F(3, 2)), gain)
        operand = (-2, 4, 2, 2)
    return exact, direct, transform, ((0, 0, 0, 0), operand, (0, 0, 0, 0), (0, 0, 0, 0))


def validate_case(case):
    exact, direct, transform, activation = oracle(case)
    assert tuple(map(F, case["reference"])) == exact
    assert tuple(map(F, case["common_source"])) == direct
    assert tuple(tuple(map(F, row)) for row in case["transformed_activation"]) == activation
    errors = {}
    for name, result in (("im2col", direct), ("winograd", transform)):
        assert tuple(map(F, case["outputs"][name])) == result
        pre = sum((x - y) ** 2 for x, y in zip(exact, result))
        assert all(value + 1 > 0 for value in exact + result)
        assert F(case["sse"][name]["pre"]) == F(case["sse"][name]["active"]) == pre
        assert max(exact) == exact[1]
        threshold = sum((value - exact[1]) ** 2 for value in result if value > exact[1])
        assert F(case["sse"][name]["threshold"]) == threshold
        errors[name] = pre, threshold
    lam = F(case["lambda"])
    direct_pre, direct_post = errors["im2col"]
    winograd_pre, winograd_post = errors["winograd"]
    reversal = winograd_pre < direct_pre and direct_post < winograd_post
    e2m1 = case["format"] == "e2m1"
    assert (winograd_pre < direct_pre) == (lam < (F(3, 13) if e2m1 else F(1, 2)))
    assert reversal == (lam < (F(3, 13) if e2m1 else F(17, 36)))
    assert (direct_post == 0) == (e2m1 or lam <= F(15, 28))
    return reversal


def verify_native(protocol):
    for value in map(F, protocol["source_row"]):
        data = struct.pack(">f", float(value))
        assert data[-2:] == b"\x00\x00" and F(struct.unpack(">f", data)[0]) == value


def controls(witness, names):
    invalid_cases = []
    wrong_operand = copy.deepcopy(witness)
    wrong_operand["transformed_activation"][1] = ["0", "1/2", "1", "0"]
    invalid_cases.append(wrong_operand)
    wrong_loss = copy.deepcopy(witness)
    wrong_loss["sse"]["im2col"]["threshold"] = witness["sse"]["im2col"]["pre"]
    invalid_cases.append(wrong_loss)
    wrong_control = copy.deepcopy(witness)
    wrong_control["common_source"][0] = str(F(witness["common_source"][0]) + 1)
    invalid_cases.append(wrong_control)
    for name, case in zip(names, invalid_cases):
        try:
            validate_case(case)
        except AssertionError:
            continue
        raise AssertionError("accepted corrupted case: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    protocol = json.loads(raw)
    verify_native(protocol)
    witness = protocol["witness"]
    witnesses, reversals = {}, dict.fromkeys(protocol["formats"], 0)
    checked = 0
    with (args.directory / "cases.jsonl").open() as stream:
        for key in product(protocol["lambda"], protocol["mu"], protocol["formats"]):
            case = json.loads(next(stream))
            assert tuple(case[name] for name in ("lambda", "mu", "format")) == key
            reverses = validate_case(case)
            checked += 1
            reversals[case["format"]] += int(reverses)
            if (case["lambda"], case["mu"]) == (witness["lambda"], witness["mu"]):
                assert reverses
                witnesses[case["format"]] = case
        assert not next(stream, "")
    controls(witnesses["e2m1"], protocol["negative_controls"])
    result = {
        "status": "complete",
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "protocol_sha256": DIGEST,
        "checked_cases": checked,
        "reversals": reversals,
        "witness_sse": {name: case["sse"] for name, case in witnesses.items()},
        "rejected_controls": protocol["negative_controls"],
    }
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
