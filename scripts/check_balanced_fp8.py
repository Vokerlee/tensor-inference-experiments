"""Reject the eight frozen native-word, statistic and receiving-label corruptions."""

import argparse
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path

from audit_balanced_fp8 import derive, verify


def controls(directory, protocol):
    expected = derive(directory, protocol)
    report = json.loads((directory / "report.json").read_text())
    outputs = json.loads((directory / "outputs.json").read_text())
    verify(report, outputs, expected)
    records = []
    for name in ("wrong-scale", "unbalanced-pattern", "wrong-bf16-word", "wrong-fp8-code",
                 "wrong-diagonal-metric", "missing-output", "wrong-receiving-loss", "wrong-budget-label"):
        bad, out = deepcopy(report), deepcopy(outputs)
        source = bad["sources"][0]
        if name == "wrong-scale":
            source["scale_exponent"] += 1
        elif name == "unbalanced-pattern":
            source["pattern"][0] *= -1
        elif name == "wrong-bf16-word":
            source["bf16_words"][0] ^= 1
        elif name == "wrong-fp8-code":
            source["fp8_codes"][0] ^= 1
        elif name in ("wrong-diagonal-metric", "wrong-receiving-loss"):
            key = "receiver_diagonal_residual_energy" if name == "wrong-diagonal-metric" else "receiving_sse"
            value = Fraction(*map(int, source[key])) + 1
            source[key] = [str(value.numerator), str(value.denominator)]
        elif name == "missing-output":
            out["sources"][0]["fine_units"].pop()
        else:
            labels = bad["fp8_feasible_at_witness"]
            bad["fp8_feasible_at_witness"] = [not labels[0], labels[1]] if labels is not None else [True, False]
        try:
            verify(bad, out, expected)
        except ValueError:
            records.append({"control": name, "rejected": True})
        else:
            raise ArithmeticError("damage accepted: " + name)
    result = {"status": "PASS", "rejected_controls": len(records), "controls": records,
              "protocol_sha256": protocol}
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
