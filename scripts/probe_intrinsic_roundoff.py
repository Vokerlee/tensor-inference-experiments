"""Information-only screen for intrinsic rounding observations on old product tapes.

No new multiplication is performed. Exact interval sums are an optimistic
information screen, not an implemented low-cost monitor or neural certificate.
"""

import argparse
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np

from experiment_evidence import save_report, source_provenance
from intrinsic_roundoff import certifies, power, trace


ROOT = Path(__file__).resolve().parents[1]
PARENT = "2026-12-09-prefix-tie-mask"
PARENT_SHA = "7121dc903acb6c452833a397d1d152af0947171280e40962a717f29fcf0b5465"
PRECISIONS = (8, 11, 16)
BUDGETS = ("1/200", "1/100", "1/50", "1/20")


def load_words():
    folder = ROOT / "reports/statistics" / PARENT
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = (folder / "evidence.zip").read_bytes()
    assert sha256(raw).hexdigest() == manifest["archive_sha256"] == PARENT_SHA
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        assert all(sha256(archive.read(name)).hexdigest() == digest for name, digest in manifest["members"].items())
        assert json.loads(gzip.decompress(archive.read("checks/independent-audit.json.gz")))["status"] == "complete"
        payload = archive.read("gpu/inputs.npz")
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        words = arrays["frozen_pv"]
    assert words.shape == (144, 256) and words.dtype == np.uint32
    return words


def word(value):
    if value:
        assert power(-126) <= abs(value) < power(128)
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running", "scope": __doc__,
        **source_provenance(ROOT, (Path(__file__).name, "intrinsic_roundoff.py",
                                  "experiment_evidence.py", "array_evidence_audit.py")),
        "parent": PARENT, "parent_sha256": PARENT_SHA, "precisions": list(PRECISIONS),
        "budgets": list(BUDGETS), "reference": "Ordered p24 RNE sum of the same supplied binary32 products",
        "information_model": "Exact sums of per-update intervals; t2 is GRS, t4/t8 require additional observations",
        "no_operand_quantization_or_full_fma_certificate": True,
        "physical_counter_native_network_quality_energy_or_novelty_validated": False,
        "new_models_weights_sources_or_receiving_products": False,
        "records": [], "summary": {},
    }
    save_report(args.output / "report.json", report)
    words = load_words()
    output = {
        "states": np.zeros((3, 144, 257), dtype=np.uint32),
        "flags": np.zeros((3, 144, 256), dtype=np.uint8),
        "tail8": np.zeros((3, 144, 256), dtype=np.uint8),
        "sticky8": np.zeros((3, 144, 256), dtype=np.uint8),
        "unit_exponents": np.zeros((3, 144, 256), dtype=np.int16),
    }
    for row in range(144):
        terms = [F(float(value)) for value in words[row].view(np.float32)]
        assert all(not value or power(-126) <= abs(value) < power(128) for value in terms)
        exact = sum(terms)
        reference = trace(terms, 24)[0][-1]
        reference_error = abs(reference - exact)
        gamma = F(256, (1 << 24) - 256)
        allowance = gamma * 256 * max(map(abs, terms))
        assert reference_error <= allowance
        for mode, precision in enumerate(PRECISIONS):
            states, observations, intervals, baseline = trace(terms, precision)
            candidate = states[-1]
            output["states"][mode, row] = [word(value) for value in states]
            for name in ("flags", "tail8", "sticky8"):
                output[name][mode, row] = [record[name] for record in observations]
            output["unit_exponents"][mode, row] = [record["unit"] for record in observations]
            actual = abs(candidate - reference) / abs(reference) if reference else None
            methods = {"half_ulp": (-baseline, baseline)} | {
                f"tail_{bits}": tuple(interval) for bits, interval in intervals.items()
            }
            record = {
                "row": row, "precision": precision, "exact": str(exact), "reference": str(reference),
                "candidate": str(candidate), "reference_error": str(reference_error),
                "reference_allowance": str(allowance),
                "actual_relative_error": None if actual is None else str(actual), "methods": {},
            }
            for name, (lower, upper) in methods.items():
                assert lower <= candidate - exact <= upper
                radius = max(abs(lower), abs(upper))
                passed = [certifies(candidate, radius + allowance, epsilon) for epsilon in BUDGETS]
                oracle = [certifies(candidate, radius + reference_error, epsilon) for epsilon in BUDGETS]
                assert all(not accepted or (actual is not None and actual <= F(epsilon))
                           for accepted, epsilon in zip(passed, BUDGETS, strict=True))
                record["methods"][name] = dict(lower=str(lower), upper=str(upper),
                                               certified=passed, oracle_reference_certified=oracle)
                key = f"{precision}:{name}"
                summary = report["summary"].setdefault(key, dict(
                    rows=0, certified=[0] * 4, oracle_reference_certified=[0] * 4, actual_safe=[0] * 4))
                summary["rows"] += 1
                for index, epsilon in enumerate(BUDGETS):
                    summary["certified"][index] += int(passed[index])
                    summary["oracle_reference_certified"][index] += int(oracle[index])
                    summary["actual_safe"][index] += int(actual is not None and actual <= F(epsilon))
            report["records"].append(record)
    filename = "observations.npz"
    np.savez_compressed(args.output / filename, **output)
    report.update(status="complete", trajectories=432, updates=110592, statistics=filename,
                  statistics_sha256=sha256((args.output / filename).read_bytes()).hexdigest())
    save_report(args.output / "report.json", report)
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
