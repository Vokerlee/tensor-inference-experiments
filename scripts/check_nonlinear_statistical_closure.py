"""Reject scientific corruptions against freshly independent exact references."""

import argparse
import copy
from fractions import Fraction
import json
from pathlib import Path
import resource
import time

from audit_nonlinear_statistical_closure import compare, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    _, (expected, reference_rows) = verify(args.directory, args.protocol_sha256, capture=True)
    original = json.loads((args.directory / "report.json").read_text())["results"]
    rows = [json.loads(line) for line in (args.directory / "cases.jsonl").read_text().splitlines()]
    trials = []
    for kind in ("BF16 source word", "E4 result code", "scale exponent", "mixture probability",
                 "source cross covariance", "receiving loss", "two-level gain", "stochastic variance"):
        damaged, damaged_rows = copy.deepcopy(original), copy.deepcopy(rows)
        if kind == "BF16 source word":
            damaged_rows[0]["source_bf16"][0] ^= 1
        elif kind == "E4 result code":
            damaged_rows[0]["e4_codes"][0] ^= 1
        elif kind == "scale exponent":
            damaged_rows[0]["scale_exponent"] += 1
        elif kind == "mixture probability":
            damaged_rows[0]["probability"] = str(Fraction(damaged_rows[0]["probability"]) + Fraction(1, 65536))
        elif kind == "source cross covariance":
            damaged["finite"][0]["source_second"][0][1] = "1"
        elif kind == "receiving loss":
            damaged["finite"][0]["matched_loss"] = str(Fraction(damaged["finite"][0]["matched_loss"]) + 1)
        elif kind == "two-level gain":
            damaged["decoder"]["gain"][0][1] = "0"
        else:
            damaged["stochastic"]["scalars"][0]["variance"] = "0"
        try:
            compare(damaged, damaged_rows, expected, reference_rows)
        except AssertionError as error:
            trials.append({"kind": kind, "rejected": True, "reason": str(error)})
        else:
            raise AssertionError("Accepted scientific corruption: " + kind)
    result = {"controls": trials, "count": len(trials),
              "wall_seconds": time.monotonic()-started,
              "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (args.directory / "controls.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
