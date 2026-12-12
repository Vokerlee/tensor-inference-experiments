"""Independent integer-lattice verification of a no-draw necessary screen.

No producer/core imports, new arithmetic trajectories, or random samples.
Only the declared fixed-trace information ceiling is verified.
"""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PARENT_SHA = "c14b2d5ff44e9556bddce67727d636686d818be5b5055914c81ff24801afcbfb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw_report = (args.directory / "report.json").read_bytes()
    report = json.loads(raw_report)
    assert report["status"] == "complete" and report["parent_sha256"] == PARENT_SHA
    assert report["alpha"] == "1/1000" and report["leading_bits"] == 2
    assert report["sampled_tail_bits"] == 8 and report["log2000_lower"] == "7"
    assert report["new_random_draws_or_products"] == 0
    assert report["achieved_coverage_or_physical_benefit"] is False
    assert report["precisions"] == [8, 11, 16]
    assert report["budgets"] == ["1/200", "1/100", "1/50", "1/20"]
    assert report["trajectories"] == len(report["records"]) == 432
    assert report["decisions"] == 1728
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    with localcontext() as context:
        context.prec = 50
        logarithm = Decimal(2000).ln()
        assert 7 < logarithm < 8
    folder = ROOT / "reports/statistics/2026-12-12-intrinsic-roundoff"
    parent_bytes = (folder / "evidence.zip").read_bytes()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert sha256(parent_bytes).hexdigest() == manifest["capsule_sha256"] == PARENT_SHA
    with zipfile.ZipFile(io.BytesIO(parent_bytes)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
        assert json.loads(archive.read("audit.json"))["status"] == "passed"
        parent = json.loads(archive.read("report.json"))
        with np.load(io.BytesIO(archive.read("observations.npz")), allow_pickle=False) as arrays:
            flags, units = arrays["flags"], arrays["unit_exponents"]
    assert flags.shape == units.shape == (3, 144, 256)
    assert flags.dtype == np.uint8 and units.dtype == np.int16
    summaries = {}
    identities = set()
    for old, new in zip(parent["records"], report["records"], strict=True):
        row, precision = old["row"], old["precision"]
        assert (new["row"], new["precision"]) == (row, precision)
        assert (row, precision) not in identities
        identities.add((row, precision))
        mode = [8, 11, 16].index(precision)
        active = [int(unit) - 2 for flag, unit in zip(flags[mode, row], units[mode, row], strict=True)
                  if int(flag) % 2]
        assert all(-32768 < exponent < 126 for exponent in active)
        base = min(active, default=0)
        lattice = F(1 << base) if base >= 0 else F(1, 1 << -base)
        coefficients = [1 << (exponent - base) for exponent in active]
        variance = sum(value * value for value in coefficients) * lattice * lattice
        bias = sum(coefficients) * lattice / 256
        assert new["sampled_updates"] == len(active)
        assert F(new["squared_range_sum"]) == variance
        assert F(new["tail_bias_allowance"]) == bias
        assert new["candidate"] == old["candidate"]
        assert new["reference_allowance"] == old["reference_allowance"]
        decisions = []
        for epsilon in map(F, report["budgets"]):
            remaining = abs(F(old["candidate"])) * epsilon / (1 + epsilon) - F(old["reference_allowance"]) - bias
            accepted = bool(F(old["candidate"])) and remaining >= 0
            accepted = accepted and 2 * remaining.numerator ** 2 * variance.denominator >= (
                7 * variance.numerator * remaining.denominator ** 2)
            decisions.append(accepted)
        assert new["possible"] == decisions
        summary = summaries.setdefault(str(precision), dict(
            rows=0, zero_reference_oracle_bonus=0, sampled_updates=0,
            possible=[0] * 4, actual_safe_nonzero=[0] * 4,
            deterministic_grs=[0] * 4, deterministic_tail8=[0] * 4))
        summary["rows"] += 1
        summary["sampled_updates"] += len(active)
        summary["zero_reference_oracle_bonus"] += int(not F(old["reference"]))
        for index, epsilon in enumerate(map(F, report["budgets"])):
            summary["possible"][index] += int(decisions[index])
            error = old["actual_relative_error"]
            summary["actual_safe_nonzero"][index] += int(error is not None and F(error) <= epsilon)
            summary["deterministic_grs"][index] += int(old["methods"]["tail_2"]["certified"][index])
            summary["deterministic_tail8"][index] += int(old["methods"]["tail_8"]["certified"][index])
    for summary in summaries.values():
        summary["optimistic_acceptance_ceiling_with_free_zero_bonus"] = [
            str(F(min(summary["rows"], count + summary["zero_reference_oracle_bonus"]), summary["rows"]))
            for count in summary["possible"]]
    assert report["summary"] == summaries
    audit = dict(status="passed", trajectories=432, decisions=1728,
                 log2000_50_digits=str(logarithm), report_sha256=sha256(raw_report).hexdigest(),
                 parent_sha256=PARENT_SHA, auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 scope="Necessary scalar-trace opportunity only, not achieved coverage or physical benefit")
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
