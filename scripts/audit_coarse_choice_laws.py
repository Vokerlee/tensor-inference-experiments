"""Independently audit complete coarse-choice evidence without candidate imports."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import gcd
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MODES = ("FIXED", "ADJACENT", "FULL", "UNBOUNDED")
FILES = ("scripts/coarse_choice_laws.py", "scripts/coarse_choice_oracles.py",
         "scripts/probe_coarse_choice_laws.py", "scripts/audit_coarse_choice_laws.py",
         "scripts/check_coarse_choice_laws.py", "scripts/research_log_capsule.py",
         ".github/workflows/coarse-choice-laws.yml")


class AuditError(ValueError):
    """Evidence contradicts its declared source or numerical coverage."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def expected_cases() -> list[tuple]:
    rows = set()
    for size in (1, 2, 3):
        rows.update(product((-2, -1, 0, 1, 2), repeat=size))
    for sequence in ((1, 5, 30, 180, 1080, 6480),
                     (1, 1, 10, 60, 360, 2160),
                     (1, 6, 42, 294, 2058, 14406),
                     (1, 1, 12, 84, 588, 4116),
                     (1, -1, 11, -77, 528, -3630)):
        for last in range(1, 5):
            for offset in range(-1, 2):
                final = sequence[last] + (offset if sequence[last] > 0 else -offset)
                rows.add(sequence[:last] + (final,))
    for first in (8, 9, 16, 39, 40, 41, 47, 48, 49, 64, 128, 1024):
        rows.add((first, -8))
        rows.add((first, 8))
    rows.update(((1, -1, 11), (1, 1, 11), (11, -1, 1), (11, 1, 1),
                 (-1, 1, -11), (-1, -1, -11), (0, 1, 0, -1, 11),
                 (0, 1, 0, 1, 11), (1, -1, 11, 0), (1, 1, 11, 0), (3, 1)))
    anchors = ((1, 1, 1), (3, 1), (1, 1), (0, 1, 1), (0, 0))
    result = []
    for context, collection in (("BOUND", rows), ("ACTUAL3", anchors)):
        for row in sorted(collection, key=lambda x: (len(x), x)):
            result.extend((context, row, mode) for mode in MODES)
    return result


def doubled_fine(weights: tuple, source: tuple) -> int:
    reconstructed = [min((0, 3, 6), key=lambda code: abs(code - 2 * value))
                     for value in source]
    return sum(weight * code for weight, code in zip(weights, reconstructed)) - \
        sum(weight * 2 * value for weight, value in zip(weights, source))


def finite_profiles(context: str, weights: tuple, mode: str) -> dict:
    alphabet = range(3 if context == "BOUND" else 4)
    pairs = []
    for source in alphabet:
        if mode == "FIXED":
            codes = (0,) if source <= 1 else (3,)
        elif mode == "ADJACENT" and source in (0, 3):
            codes = (source,)
        else:
            codes = (0, 3)
        pairs.extend((source, code) for code in codes)
    results = {}
    for choices in product(pairs, repeat=len(weights)):
        source, codes = tuple(x[0] for x in choices), tuple(x[1] for x in choices)
        if context == "ACTUAL3" and 3 not in source:
            continue
        error = sum(2 * weight * code for weight, code in zip(weights, codes)) - \
            sum(2 * weight * value for weight, value in zip(weights, source))
        key = (error * error, codes)
        if source not in results:
            results[source] = [doubled_fine(weights, source), error, codes, 1]
        else:
            entry = results[source]
            entry[3] += 1
            if key < (entry[1] ** 2, entry[2]):
                entry[1], entry[2] = error, codes
    return results


def load_payload(directory: Path) -> dict:
    result = {name: json.loads((directory / (name + ".json")).read_text())
              for name in ("metadata", "cases", "report")}
    result["profiles"] = [json.loads(line) for line in
                          (directory / "profiles.jsonl").read_text().splitlines()]
    return result


def audit_payload(payload: dict, protocol_sha256: str) -> dict:
    metadata = payload["metadata"]
    require(metadata["format"] == "coarse-choice-law-v1", "wrong evidence format")
    require(metadata["protocol_sha256"] == protocol_sha256, "protocol mismatch")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(metadata["source_commit"] == head, "source commit mismatch")
    require(metadata["source_sha256"] == {
        name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
        "source hash/coverage mismatch")
    require(metadata["profile_columns"] == ["case", "source", "fine_doubled",
            "coarse_doubled", "coarse_argmin", "finite_choices"], "profile schema")
    require(metadata["contrast_convention"] ==
            "coarse_doubled**2-fine_doubled**2; physical/4", "loss normalization")
    expected = expected_cases()
    require(len(payload["cases"]) == len(expected) <= 1200, "case coverage")
    profiles = payload["profiles"]
    require(len(profiles) <= 100000, "source-profile cap")
    cursor = 0
    counts = Counter()
    for index, (context, weights, mode) in enumerate(expected):
        case = payload["cases"][index]
        require((case["index"], case["context"], tuple(case["row"]), case["mode"])
                == (index, context, weights, mode), f"case identity {index}")
        alphabet = range(3 if context == "BOUND" else 4)
        source_list = [source for source in product(alphabet, repeat=len(weights))
                       if context == "BOUND" or 3 in source]
        table = None if mode == "UNBOUNDED" else finite_profiles(context, weights, mode)
        begin = cursor
        contrasts = []
        for source in source_list:
            require(cursor < len(profiles), f"missing source {index}/{source}")
            record = profiles[cursor]
            require(len(record) == 6 and record[:2] == [index, list(source)],
                    f"source ordering/coverage {index}/{source}")
            _, _, fine, coarse, codes, choices = record
            require(len(codes) == len(weights), "coarse vector shape")
            require(all(type(code) is int and code % 3 == 0 for code in codes),
                    "illegal coarse code")
            measured = sum(2 * weight * code for weight, code in zip(weights, codes)) - \
                sum(2 * weight * value for weight, value in zip(weights, source))
            require(coarse == measured, f"coarse error {index}/{source}")
            require(fine == doubled_fine(weights, source), f"fine error {index}/{source}")
            if table is not None:
                require([fine, coarse, tuple(codes), choices] == table[source],
                        f"finite optimum/witness/count {index}/{source}")
            else:
                divisor = gcd(*weights)
                target_twice = sum(2 * weight * value for weight, value in zip(weights, source))
                residue = target_twice % (6 * divisor) if divisor else 0
                distance = min(residue, 6 * divisor - residue) if divisor else 0
                require(abs(coarse) == distance and choices is None,
                        f"unbounded image-lattice optimum {index}/{source}")
            contrasts.append(coarse * coarse - fine * fine)
            cursor += 1
        safe = min(contrasts) >= 0
        supported = not (context == "ACTUAL3" and mode in ("FULL", "UNBOUNDED"))
        proposed = case["predicted_safe"]
        require((type(proposed) is bool and proposed == safe) if supported
                else proposed is None, f"proposed classification {index}")
        require(case["records_begin"] == begin and case["records_end"] == cursor
                and case["source_count"] == len(source_list), f"case profile span {index}")
        minimum = min(contrasts)
        require(case["minimum_contrast"] == minimum and
                case["minimum_record"] == begin + contrasts.index(minimum) and
                case["universal_safe"] == safe, f"case minimum/safety {index}")
        counts["cases"] += 1
        counts["safe" if safe else "unsafe"] += 1
        counts["predicted_cases"] += int(supported)
        counts["unsupported_cases"] += int(not supported)
        counts["class_mismatches"] += 0
    require(cursor == len(profiles), "extra or missing source profiles")
    counts["source_profiles"] = cursor
    require(payload["report"]["counts"] == dict(counts) and
            payload["report"]["status"] == "PASS", "aggregate result mismatch")
    return {"status": "PASS", "counts": dict(counts), "candidate_imports": False,
            "finite_oracle": "Cartesian scalar(source,code) pairs and direct products",
            "unbounded_oracle": "exact modular image-lattice distance, no code window"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    result = audit_payload(load_payload(args.directory), args.protocol_sha256)
    (args.directory / "audit.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
