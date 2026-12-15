"""Reject the eight frozen scientific corruptions using independent references."""

import argparse
import copy
from fractions import Fraction as F
import json
from pathlib import Path
import resource
import time

from audit_receiver_certified_rounding import equal, expected_receiver, expected_scalar, load_protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    protocol = load_protocol(args.protocol_sha256)
    scalar = guard = None
    with (args.directory / "cases.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] != "scalar":
                break
            if row["status"] == "guard":
                guard = guard or row
            elif row["other"] is not None and row["n"] > 0 and F(row["bound"]) > 0:
                scalar = scalar or row
            if scalar is not None and guard is not None:
                break
    assert scalar is not None and guard is not None
    aligned_case = next(c for c in protocol["receiver_cases"] if c["name"] == "aligned")
    cancellation_case = next(c for c in protocol["receiver_cases"] if c["name"] == "cancellation")
    aligned, cancellation = expected_receiver(aligned_case), expected_receiver(cancellation_case)
    controls = []
    for name in protocol["corruptions"]:
        original = (guard if name == "source guard" else
                    cancellation if name == "cancellation RN loss" else
                    aligned if name in ("receiving actual loss", "budget admission") else scalar)
        damaged = copy.deepcopy(original)
        if name == "finite threshold count":
            damaged["n"] += 1
        elif name == "nearest E4 code":
            damaged["rn"] ^= 1
        elif name == "finite SR count":
            damaged["sr_n"] += 1
        elif name == "source guard":
            damaged["status"] = "ok"
        elif name == "candidate bound":
            damaged["bound"] = "0"
        elif name == "receiving actual loss":
            damaged["candidate_loss"] = "0"
        elif name == "budget admission":
            damaged["candidate_admit"] = not damaged["candidate_admit"]
        else:
            damaged["rn_loss"] = "1"
        if original["kind"] == "scalar":
            expected = expected_scalar(original["word"], F(original["scale"]), F(original["rho"]), original["bits"])
        else:
            expected = expected_receiver(cancellation_case if original["name"] == "cancellation" else aligned_case)
        try:
            equal(damaged, expected, name)
        except AssertionError as error:
            controls.append({"kind": name, "rejected": True, "reason": str(error)})
        else:
            raise AssertionError("accepted scientific corruption: " + name)
    result = {"controls": controls, "count": len(controls), "wall_seconds": time.monotonic() - started,
              "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (args.directory / "controls.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
