"""Independent integer-dyadic replay of all archived observation contracts.

NumPy only decodes array containers. All bounds, conversions and certificate
checks below use Python integers in units of the least positive FP32 value;
the producer and its rounding helpers are deliberately not imported.
"""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "reports/statistics/2026-11-24-selective-reference"
FIELDS = {"lower", "upper", "uniform_lower", "uniform_upper", "certified",
          "uniform_certified", "legacy_all", "box_all", "candidate_word", "reference_word"}
BOUNDS = {"lower", "upper", "uniform_lower", "uniform_upper"}
FLAGS = {"certified", "uniform_certified", "legacy_all", "box_all"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def units(word):
    """Exact signed finite FP32 value divided by 2**-149."""
    exponent, fraction = (word >> 23) & 255, word & 0x7FFFFF
    require(exponent != 255, "nonfinite input")
    magnitude = ((1 << 23) | fraction) << (exponent - 1) if exponent else fraction
    return -magnitude if word & 0x80000000 else magnitude


def bf16_word(value):
    """Exact integer rounding to BF16, normalizing both numeric zeros."""
    sign = 0x8000 if value < 0 else 0
    magnitude = abs(value)
    shift = max(16, magnitude.bit_length() - 8)
    quotient, remainder = divmod(magnitude, 1 << shift)
    half = 1 << (shift - 1)
    quotient += remainder > half or (remainder == half and quotient & 1)
    rounded = quotient << shift
    if not rounded:
        return 0
    if rounded < 1 << 23:
        return sign | (rounded >> 16)
    exponent = rounded.bit_length() - 23
    if exponent >= 255:
        return sign | 0x7F80
    fraction = (rounded >> (rounded.bit_length() - 8)) - 128
    return sign | (exponent << 7) | fraction


def endpoint_certificate(low_word, high_word, exact_low, exact_high):
    low = units(low_word)
    require(low <= exact_low, "lower enclosure is inward")
    if high_word == 0x7F800000:
        return False
    high = units(high_word)
    require(high >= exact_high, "upper enclosure is inward")
    a, b = bf16_word(low), bf16_word(high)
    return a == b and (b & 0x7F80) != 0x7F80


def audit_panel(candidate, error, reference, accepted, repaired, record):
    require(len(candidate) > 0 and all(len(x) == len(candidate) for x in
            (error, reference, accepted, repaired)), "panel lengths differ")
    c, e, r = ([units(word) for word in values] for values in (candidate, error, reference))
    require(all(radius >= 0 for radius in e), "negative error bound")
    require(all(abs(x - y) <= radius for x, y, radius in zip(c, r, e)), "reference violates bound")
    # The archived repaired output has a bitwise contract, including signed zero.
    for raw, actual in zip(reference, repaired):
        expected = ((raw + 0x7FFF + ((raw >> 16) & 1)) >> 16) & 0xFFFF
        require(actual == expected, "repaired BF16 output differs bitwise")
    lower = max(0, max(abs(value) - radius for value, radius in zip(c, e)))
    upper = max(abs(value) + radius for value, radius in zip(c, e))
    maximum, radius = max(map(abs, c)), max(e)
    uniform_lower, uniform_upper = max(0, maximum - radius), maximum + radius
    certificate = endpoint_certificate(record["lower"], record["upper"], lower, upper)
    uniform = endpoint_certificate(record["uniform_lower"], record["uniform_upper"],
                                   uniform_lower, uniform_upper)
    require(certificate == record["certified"] and uniform == record["uniform_certified"],
            "certificate flag differs from reported endpoint conversion")
    actual = bf16_word(max(map(abs, r)))
    require(record["reference_word"] == actual, "reference absmax differs")
    require(record["candidate_word"] == bf16_word(maximum), "candidate absmax differs")
    for flag, endpoint in ((certificate, record["lower"]), (uniform, record["uniform_lower"])):
        require(not flag or bf16_word(units(endpoint)) == actual, "false absmax certificate")
    require(record["legacy_all"] == all(accepted), "archived acceptance reduction differs")
    exact_box = all(bf16_word(value - rad) == bf16_word(value + rad)
                    for value, rad in zip(c, e))
    require(not record["box_all"] or exact_box, "false element box certificate")
    exact_max = bf16_word(lower) == bf16_word(upper) and bf16_word(upper) < 0x7F80
    exact_uniform = (bf16_word(uniform_lower) == bf16_word(uniform_upper)
                     and bf16_word(uniform_upper) < 0x7F80)
    return dict(panels=1, certified=int(certificate), uniform_certified=int(uniform),
                legacy_all=int(all(accepted)), box_all=int(record["box_all"]),
                certified_without_legacy=int(certificate and not all(accepted)),
                certified_without_box=int(certificate and not record["box_all"]),
                candidate_amax_mismatches=int(record["candidate_word"] != actual),
                exact_amax_certified=int(exact_max), exact_uniform_certified=int(exact_uniform),
                exact_box_all=int(exact_box), elements=len(c))


def audit_case(directory, case):
    relative = Path(case["input"])
    require(not relative.is_absolute() and ".." not in relative.parts, "invalid input path")
    source = INPUT / relative
    require(digest(source) == case["input_sha256"], "input hash differs")
    relative = Path(case["arrays"])
    require(relative.name == str(relative), "invalid result path")
    path = directory / relative
    require(digest(path) == case["arrays_sha256"], "result array hash differs")
    with np.load(source, allow_pickle=False) as data:
        inputs = {name: data[name] for name in ("candidate_fp32", "error_bound", "reference_fp32",
                                               "accepted", "output_bf16")}
    shape = inputs["candidate_fp32"].shape
    require(list(shape) == case["shape"] and len(shape) == 2 and min(shape) > 0, "input shape differs")
    for name, value in inputs.items():
        dtype = np.bool_ if name == "accepted" else np.uint16 if name == "output_bf16" else np.float32
        require(value.dtype == dtype and value.shape == shape, "input dtype or shape differs")
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == FIELDS, "result fields differ")
        arrays = {key: data[key] for key in FIELDS}
    output_shape = (shape[0], (shape[1] + 127) // 128)
    for key, value in arrays.items():
        dtype = np.float32 if key in BOUNDS else np.bool_ if key in FLAGS else np.uint16
        require(value.dtype == dtype and value.shape == output_shape, "result dtype or shape differs")
    words = {key: value.view(np.uint32) if value.dtype == np.float32 else value
             for key, value in inputs.items()}
    encoded = {key: value.view(np.uint32) if key in BOUNDS else value for key, value in arrays.items()}
    totals = {}
    for row in range(shape[0]):
        for panel, start in enumerate(range(0, shape[1], 128)):
            record = {key: value[row, panel].item() for key, value in encoded.items()}
            values = [words[key][row, start:start + 128].tolist() for key in
                      ("candidate_fp32", "error_bound", "reference_fp32", "accepted", "output_bf16")]
            result = audit_panel(*values, record)
            for key, value in result.items():
                totals[key] = totals.get(key, 0) + value
    require(all(totals[key] == value for key, value in case["counts"].items()), "reported counts differ")
    return dict(input=case["input"], counts=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "complete" and report["panel_columns"] == 128, "incomplete report")
    provenance = report["provenance"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(provenance["experiments"] == dict(commit=commit, dirty=False), "source revision differs")
    for name, expected in provenance["source_sha256"].items():
        require(Path(name).name == name and digest(ROOT / "scripts" / name) == expected, "source hash differs")
    index_path = INPUT / "evidence.json"
    require(digest(index_path) == report["input_index_sha256"], "input index differs")
    index = json.loads(index_path.read_text())
    entries = [item for item in index["files"] if item["kind"] == "referenced-array"
               and item["archive"].startswith("selective-operators-") and item["archive"].endswith("-audit.npz")]
    require(len(report["cases"]) == len(entries) == 24, "incomplete corpus")
    for case, entry in zip(report["cases"], entries):
        require(case["input"] == entry["archive"] and case["input_sha256"] == entry["sha256"],
                "input ordering or identity differs")
    cases = [audit_case(directory, case) for case in report["cases"]]
    totals = {key: sum(case["counts"][key] for case in cases) for key in cases[0]["counts"]}
    require(all(totals[key] == value for key, value in report["counts"].items()), "aggregate counts differ")
    audit = dict(status="complete", oracle="exact integer FP32 units; producer not imported",
                 cases=cases, counts=totals, false_certificates=0, bound_violations=0)
    (directory / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
