"""Independently replay the prespecified four-coordinate support experiment.

Box/simplex vertices and integer quarter-units replace the producer's sorted
fractional fill. No producer, support module, model or numerical package is
imported. An audit pass covers this finite algebraic domain, not a hardware
certificate, controller, complete provenance closure or neural-quality result.
The fourth-named quantities are squared-coefficient linear variance proxies;
neither a complete fourth moment nor a rounding distribution is validated.
"""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
GAP_NAMES = (
    "mean_reduction",
    "metadata_gap",
    "information_gap",
    "fourth_metadata_gap",
)
PRODUCER_SOURCES = {
    "probe_quantization_support.py",
    "quantization_support.py",
    "experiment_evidence.py",
}


def quarter_text(numerator: int) -> str:
    """Use the producer's canonical rational text without floating arithmetic."""
    value = Fraction(numerator, 4)
    return f"{value.numerator}/{value.denominator}"


@lru_cache(maxsize=8192)
def vertex_maximum(coefficients: tuple[int, ...], total: int, maximum: int) -> int:
    """Maximize over vertices with at most one non-boundary coordinate.

    Total, maximum and the returned objective use integer quarter-units.
    Every other coordinate is either zero or maximum. This does not sort the
    coefficients or call the fractional-fill or threshold-table construction.
    """
    size = len(coefficients)
    if maximum == 0:
        if total != 0:
            raise ValueError("A zero maximum requires a zero total")
        return 0
    if not 0 <= total <= size * maximum:
        raise ValueError("Infeasible box/simplex summaries")

    best = None
    for fractional in range(size):
        other = tuple(index for index in range(size) if index != fractional)
        for mask in range(1 << len(other)):
            full = tuple(index for bit, index in enumerate(other) if mask & (1 << bit))
            remainder = total - len(full) * maximum
            if not 0 <= remainder <= maximum:
                continue
            objective = maximum * sum(coefficients[index] for index in full)
            objective += remainder * coefficients[fractional]
            best = objective if best is None else max(best, objective)
    if best is None:
        raise AssertionError("A feasible compact box/simplex must have a vertex")
    return best


@lru_cache(maxsize=8192)
def sparse_ceiling(coefficients: tuple[int, ...], total: int, maximum: int) -> int:
    """Evaluate ranks 0, 1, n using a pairwise second-largest selection.

    For this experiment n=4. The maximum over pairwise minima is the second
    largest coefficient, including ties. No prepared support table is reused.
    """
    largest = max(coefficients)
    second = max(min(left, right) for left, right in combinations(coefficients, 2))
    excess = sum(value - second for value in coefficients if value > second)
    return min(largest * total, second * total + excess * maximum,
               sum(coefficients) * maximum)


def check_recorded_sources(report: dict, directory: Path) -> dict:
    """Check listed snapshots and available Git blobs without importing code.

    Isolated squash publication can leave the original local dev revision
    unavailable in a fresh clone. Hash-bound snapshots still identify the
    listed source bytes; that does not verify the unavailable Git ancestry.
    """
    if report["experiments"]["dirty"] is not False:
        raise ValueError("The experiment must record a clean source revision")
    revision = report["experiments"]["commit"]
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("A complete Git object ID is required")
    hashes = report["source_sha256"]
    if set(hashes) != PRODUCER_SOURCES:
        raise ValueError("Unexpected listed producer source set")
    if report["source_snapshot_directory"] != "executed-source":
        raise ValueError("Unexpected source snapshot directory")
    revision_available = subprocess.run(
        ["git", "cat-file", "-e", f"{revision}^{{commit}}"], cwd=ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    ).returncode == 0
    for name in PRODUCER_SOURCES:
        data = (directory / "executed-source" / name).read_bytes()
        if sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"Recorded source snapshot mismatch: {name}")
        if revision_available:
            blob = subprocess.check_output(
                ["git", "show", f"{revision}:scripts/{name}"], cwd=ROOT
            )
            if sha256(blob).hexdigest() != hashes[name]:
                raise ValueError(f"Recorded source Git blob mismatch: {name}")
    return {
        "listed_snapshots_hash_matched": True,
        "original_revision_available": revision_available,
        "original_git_blobs_checked": revision_available,
        "transitive_dependency_closure_checked": False,
    }


def replay() -> dict:
    """Reconstruct all histograms and first maximum-gap witnesses exactly."""
    histograms = {name: Counter() for name in GAP_NAMES}
    witnesses = {}
    statistics_hash = sha256()
    cases = improvements = 0
    for coefficients in product((0, 1, 4), repeat=4):
        squared = tuple(value * value for value in coefficients)
        largest = max(coefficients)
        for variance in product(range(5), repeat=4):
            total, maximum = sum(variance), max(variance)
            actual = sum(d * v for d, v in zip(coefficients, variance, strict=True))
            full = vertex_maximum(coefficients, total, maximum)
            sparse = sparse_ceiling(coefficients, total, maximum)
            baseline = largest * total
            assert actual <= full <= sparse <= baseline

            actual_fourth = sum(d * v for d, v in zip(squared, variance, strict=True))
            full_fourth = vertex_maximum(squared, total, maximum)
            sparse_fourth = sparse_ceiling(squared, total, maximum)
            one_table = largest * sparse
            assert actual_fourth <= full_fourth <= sparse_fourth <= one_table
            assert one_table <= largest * largest * total
            case_record = [
                list(coefficients), [quarter_text(value) for value in variance],
                *map(quarter_text, (actual, full, sparse, baseline, actual_fourth,
                                    full_fourth, sparse_fourth, one_table)),
            ]
            statistics_hash.update(
                (json.dumps(case_record, separators=(",", ":")) + "\n").encode("utf-8")
            )

            gaps = {
                "mean_reduction": baseline - sparse,
                "metadata_gap": sparse - full,
                "information_gap": full - actual,
                "fourth_metadata_gap": sparse_fourth - full_fourth,
            }
            for name, numerator in gaps.items():
                histograms[name][quarter_text(numerator)] += 1
                if name not in witnesses or numerator > witnesses[name][0]:
                    witnesses[name] = (numerator, {
                        "gap": quarter_text(numerator),
                        "coefficients": list(coefficients),
                        "variance": [quarter_text(value) for value in variance],
                    })
            improvements += sparse < baseline
            cases += 1
    assert cases == 50625
    return {
        "cases": cases,
        "strict_improvements": improvements,
        "per_case_statistics_sha256": statistics_hash.hexdigest(),
        "histograms": {name: dict(counts) for name, counts in histograms.items()},
        "witnesses": {name: witness for name, (_, witness) in witnesses.items()},
    }


def same_json_value(actual: object, expected: object) -> bool:
    """Compare values without accepting booleans or floats as integer counts."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_json_value(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_json_value(left, right)
            for left, right in zip(actual, expected, strict=True)
        )
    return actual == expected


def check_report(report: dict, directory: Path) -> dict:
    """Validate records and snapshots against an independent reconstruction."""
    header = {
        "status": "complete",
        "coefficients": [0, 1, 4],
        "variances": [quarter_text(value) for value in range(5)],
        "dimension": 4,
        "sparse_ranks": [0, 1, 4],
        "quantity_contract": {
            "linear_target": "sum_i d_i * v_i",
            "squared_coefficient_target": "sum_i d_i**2 * v_i",
            "full_fourth_moment_validated": False,
            "rounding_law_validated": False,
        },
        "per_case_statistics_encoding": "compact UTF-8 JSON arrays, LF per case",
        "per_case_statistics_fields": [
            "coefficients", "variance", "actual", "full", "sparse", "baseline",
            "actual_fourth", "tight_fourth", "two_table", "one_table",
        ],
    }
    for name, value in header.items():
        if not same_json_value(report.get(name), value):
            raise ValueError(f"Unexpected report field: {name}")
    source_validation = check_recorded_sources(report, directory)
    expected = replay()
    for name, value in expected.items():
        if not same_json_value(report.get(name), value):
            raise ValueError(f"Independent replay differs: {name}")
    return {
        "statistics": expected,
        "quantity_contract": header["quantity_contract"],
        "source_validation": source_validation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.relative_to(ROOT / "results")
    raw = (directory / "report.json").read_bytes()
    checked = check_report(json.loads(raw), directory)
    expected = checked["statistics"]
    print(json.dumps({
        "status": "complete",
        "cases": expected["cases"],
        "strict_improvements": expected["strict_improvements"],
        "per_case_statistics_sha256": expected["per_case_statistics_sha256"],
        "report_sha256": sha256(raw).hexdigest(),
        "auditor_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "method": "box/simplex vertex enumeration in integer quarter-units",
        "quantity_contract": checked["quantity_contract"],
        "source_validation": checked["source_validation"],
        "scope": "finite support domain and listed source snapshots only",
    }))


if __name__ == "__main__":
    main()
