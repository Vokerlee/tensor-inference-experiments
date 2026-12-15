"""Reject the eight frozen producer, conversion and receiving corruptions."""

import argparse
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path

from audit_normalized_fp8 import derive, verify


def controls(directory, protocol):
    expected = derive(directory, protocol)
    report = json.loads((directory / "report.json").read_text())
    outputs = json.loads((directory / "outputs.json").read_text())
    verify(report, outputs, expected)
    records = []
    for name in ("wrong-producer-input", "missing-square-prefix", "wrong-sqrt-word",
                 "wrong-bf16-store", "wrong-fp8-code", "wrong-balanced-pattern",
                 "wrong-receiving-sse", "wrong-budget-label"):
        bad = deepcopy(report)
        source = bad["sources"][0]
        if name == "wrong-producer-input":
            source["producer"]["input_bf16_words"][0] ^= 1
        elif name == "missing-square-prefix":
            source["producer"]["square_prefix_f32_words"].pop()
        elif name == "wrong-sqrt-word":
            source["producer"]["sqrt_f32_word"] += 1
        elif name == "wrong-bf16-store":
            source["producer"]["stored_bf16_words"][0] ^= 1
        elif name == "wrong-fp8-code":
            source["fp8_codes"][0] ^= 1
        elif name == "wrong-balanced-pattern":
            source["signs"][0] *= -1
        elif name == "wrong-receiving-sse":
            value = Fraction(*map(int, source["receiving_sse"])) + 1
            source["receiving_sse"] = [str(value.numerator), str(value.denominator)]
        elif bad["fp8_feasible_at_witness"] is not None:
            bad["fp8_feasible_at_witness"][0] = not bad["fp8_feasible_at_witness"][0]
        else:
            bad["unequal_receiving_losses"] = not bad["unequal_receiving_losses"]
        try:
            verify(bad, outputs, expected)
        except ValueError:
            records.append({"control": name, "rejected": True})
        else:
            raise ArithmeticError("damage accepted: " + name)
    result = {"status": "PASS", "rejected_controls": len(records),
              "controls": records, "protocol_sha256": protocol}
    (directory / "controls.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(controls(args.directory, args.protocol_sha256)))


if __name__ == "__main__":
    main()
