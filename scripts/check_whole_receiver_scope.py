"""Reject the eight frozen damage controls without importing candidate helpers."""

import argparse
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import tempfile

from audit_whole_receiver_scope import derive, outer, range_bound, verify


def controls(directory, protocol):
    expected = derive(directory, protocol)
    verify(json.loads((directory / "report.json").read_text()), expected)
    records = []
    for name in ("understated-full-upper", "overstated-full-lower", "padding-as-k",
                 "missing-panel", "modified-panel-lower", "wrong-weight-identity"):
        bad = deepcopy(expected)
        if name == "understated-full-upper":
            bad["cases"][1]["frame"]["lambda_upper"] = ["0", "1"]
        elif name == "overstated-full-lower":
            bad["cases"][1]["frame"]["lambda_lower"] = ["9", "1"]
        elif name == "padding-as-k":
            bad["cases"][0]["k"] = 256
        elif name == "missing-panel":
            bad["cases"][0]["panels"].pop()
        elif name == "modified-panel-lower":
            value = Fraction(*map(int, bad["cases"][0]["panels"][0]["lambda_max_lower"])) + 1
            bad["cases"][0]["panels"][0]["lambda_max_lower"] = [str(value.numerator), str(value.denominator)]
        else:
            bad["reconstructed_sha256"] = "0" * 64
        try:
            verify(bad, expected)
        except ValueError:
            records.append({"control": name, "rejected": True})
        else:
            raise ArithmeticError("damage was accepted: " + name)
    frame = json.loads((directory / "frame.json").read_text())
    word = frame["saved-expansion"]["words"][0][0]
    frame["saved-expansion"]["words"][0][0] = f"{int(word, 16) ^ 1:016x}"
    with tempfile.TemporaryDirectory(prefix="receiver-damage-", dir=directory.parent) as tmp:
        target = Path(tmp)
        (target / "metadata.json").write_bytes((directory / "metadata.json").read_bytes())
        (target / "frame.json").write_text(json.dumps(frame))
        try:
            derive(target, protocol)
        except AssertionError:
            records.append({"control": "changed-frame-without-hash", "rejected": True})
        else:
            raise ArithmeticError("modified frame identity was accepted")
    # A duplicated-column frame has no valid positive lower bound on Q^TQ.
    s = outer([[1, 1], [0, 0]])
    if range_bound(s)[0] > 0:
        raise ArithmeticError("singular frame incorrectly admitted")
    records.append({"control": "singular-frame", "rejected": True,
                    "s_min": range_bound(s)[0]})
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
