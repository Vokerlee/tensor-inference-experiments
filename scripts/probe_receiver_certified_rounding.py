"""Exercise the frozen native finite-probability rounding policy; stdlib only."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import time

from receiver_certified_rounding import receiver_record, scalar_record


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/receiver-certified-rounding-20261216/protocol.json"
PROTOCOL_SHA = "4867a67b903a2b1a00aaf878c6752b291ec32b2618d6c33ac3c859fb043d62d7"
SOURCES = ("data/receiver-certified-rounding-20261216/protocol.json",
           "scripts/receiver_certified_rounding.py", "scripts/probe_receiver_certified_rounding.py",
           "scripts/audit_receiver_certified_rounding.py", "scripts/check_receiver_certified_rounding.py",
           ".github/workflows/receiver-certified-rounding.yml", "scripts/research_log_capsule.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == args.protocol_sha256 == PROTOCOL_SHA
    protocol = json.loads(raw)
    specification = protocol["scalar_words"]
    first, last = (int(value, 16) for value in specification["positive_inclusive_range"])
    positive = set(range(first, last + 1)) | {int(v, 16) for v in specification["extra_positive"]}
    words = sorted(positive | {value | 32768 for value in positive})
    args.output.mkdir(parents=True, exist_ok=False)
    counts = {"scalar_records": 0, "guards": 0, "strictly_below_both_bounds": 0}
    records_path = args.output / "cases.jsonl"
    receivers = []
    with records_path.open("w") as stream:
        for word in words:
            for scale in protocol["scales"]:
                for ratio in protocol["ratios"]:
                    for bits in protocol["random_word_bits"]:
                        record = scalar_record(word, Fraction(scale), Fraction(ratio), bits)
                        counts["scalar_records"] += 1
                        if record["status"] == "guard":
                            counts["guards"] += 1
                        else:
                            bound = Fraction(record["bound"])
                            assert bound <= min(Fraction(record["rn_bound"]), Fraction(record["sr_bound"]))
                            if bound < min(Fraction(record["rn_bound"]), Fraction(record["sr_bound"])):
                                counts["strictly_below_both_bounds"] += 1
                        stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        for case in protocol["receiver_cases"]:
            result = receiver_record(case)
            for key, expected in case.get("expected", {}).items():
                assert result[key] == expected, (case["name"], key)
            if "coordinated_loss" in case:
                assert result["coordinated_loss"] == case["coordinated_loss"]
            receivers.append(result)
            stream.write(json.dumps(result, separators=(",", ":")) + "\n")
    assert counts["scalar_records"] <= protocol["limits"]["scalar_records"]
    assert records_path.stat().st_size < protocol["limits"]["raw_output_bytes"]
    report = {"protocol_sha256": PROTOCOL_SHA,
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "sources": [{"path": p, "sha256": sha256((ROOT / p).read_bytes()).hexdigest()} for p in SOURCES],
              "results": {"counts": counts, "receivers": receivers},
              "wall_seconds": time.monotonic() - started,
              "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
