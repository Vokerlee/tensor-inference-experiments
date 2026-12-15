"""Preserve every source minimum in the frozen coarse-choice law verification."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys

from coarse_choice_laws import FORMAT, cases, predicted_order
from coarse_choice_oracles import bezout, minimum, sources


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "scripts/coarse_choice_laws.py", "scripts/coarse_choice_oracles.py",
    "scripts/probe_coarse_choice_laws.py", "scripts/audit_coarse_choice_laws.py",
    "scripts/check_coarse_choice_laws.py", "scripts/research_log_capsule.py",
    ".github/workflows/coarse-choice-laws.yml",
)


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def produce(directory: Path, protocol_sha256: str) -> dict:
    directory = directory.resolve()
    directory.relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "format": FORMAT, "protocol_sha256": protocol_sha256,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCES},
        "python": sys.version, "platform": platform.platform(),
        "profile_columns": ["case", "source", "fine_doubled", "coarse_doubled",
                            "coarse_argmin", "finite_choices"],
        "contrast_convention": "coarse_doubled**2-fine_doubled**2; physical/4",
        "scope": "exact rank-one receiving error; not device timing or energy",
    }
    save(directory / "metadata.json", metadata)
    counts = Counter()
    records = []
    line = 0
    with (directory / "profiles.jsonl").open("w") as stream:
        for index, case in enumerate(cases()):
            if index >= 1200:
                raise ArithmeticError("frozen case cap exceeded")
            begin = line
            best = None
            lattice = bezout(case.row) if case.mode == "UNBOUNDED" else None
            for source in sources(case):
                fine, coarse, codes, choices = minimum(case, source, lattice)
                contrast = coarse * coarse - fine * fine
                profile = [index, source, fine, coarse, codes, choices]
                stream.write(json.dumps(profile, separators=(",", ":")) + "\n")
                if best is None or contrast < best[0]:
                    best = (contrast, line)
                line += 1
                if line > 100000:
                    raise ArithmeticError("frozen source-profile cap exceeded")
            if best is None:
                raise ArithmeticError("empty source domain")
            predicted = predicted_order(case)
            safe = best[0] >= 0
            records.append({
                "index": index, "context": case.context, "row": case.row,
                "mode": case.mode, "predicted_safe": predicted,
                "universal_safe": safe, "minimum_contrast": best[0],
                "minimum_record": best[1], "records_begin": begin,
                "records_end": line, "source_count": line - begin,
            })
            counts["cases"] += 1
            counts["safe" if safe else "unsafe"] += 1
            counts["predicted_cases"] += int(predicted is not None)
            counts["unsupported_cases"] += int(predicted is None)
            counts["class_mismatches"] += int(predicted is not None and predicted != safe)
    save(directory / "cases.json", records)
    counts["source_profiles"] = line
    report = {"format": FORMAT, "status": "FAIL" if counts["class_mismatches"]
              else "PASS", "counts": dict(counts), "numerical_execution": "hosted",
              "scope": metadata["scope"], "native_energy_or_task_gain": False}
    save(directory / "report.json", report)
    if counts["class_mismatches"]:
        raise ArithmeticError("proposed laws disagree with complete source/action minima")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    if len(args.protocol_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in args.protocol_sha256):
        parser.error("a lowercase SHA256 digest is required")
    print(json.dumps(produce(args.output, args.protocol_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
