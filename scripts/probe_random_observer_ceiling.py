"""No-draw opportunity ceiling from immutable internal-rounding observations.

This is not achieved sampler coverage, a hardware energy model, a complete
matmul or an end-to-end neural accuracy experiment. Primary RNE stays fixed.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from experiment_evidence import save_report, source_provenance
from random_observer_ceiling import information_floor, possible


ROOT = Path(__file__).resolve().parents[1]
PARENT = "2026-12-12-intrinsic-roundoff"
PARENT_SHA = "c14b2d5ff44e9556bddce67727d636686d818be5b5055914c81ff24801afcbfb"


def load_parent():
    folder = ROOT / "reports/statistics" / PARENT
    raw = (folder / "evidence.zip").read_bytes()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert sha256(raw).hexdigest() == manifest["capsule_sha256"] == PARENT_SHA
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest["members"].items())
        audit = json.loads(archive.read("audit.json"))
        assert audit["status"] == "passed" and audit["updates"] == 110592
        parent = json.loads(archive.read("report.json"))
        with np.load(io.BytesIO(archive.read("observations.npz")), allow_pickle=False) as arrays:
            flags, units = arrays["flags"], arrays["unit_exponents"]
    assert flags.shape == units.shape == (3, 144, 256)
    assert flags.dtype == np.uint8 and units.dtype == np.int16
    return parent, flags, units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    parent, flags, units = load_parent()
    assert parent["precisions"] == [8, 11, 16]
    assert parent["budgets"] == ["1/200", "1/100", "1/50", "1/20"]
    report = dict(
        status="running", scope=__doc__,
        **source_provenance(ROOT, (Path(__file__).name, "random_observer_ceiling.py",
                                  "experiment_evidence.py", "array_evidence_audit.py")),
        parent=PARENT, parent_sha256=PARENT_SHA, alpha="1/1000", leading_bits=2,
        sampled_tail_bits=8, log2000_lower="7", new_random_draws_or_products=0,
        achieved_coverage_or_physical_benefit=False, precisions=parent["precisions"],
        budgets=parent["budgets"], records=[], summary={})
    save_report(args.output / "report.json", report)
    for old in parent["records"]:
        row, precision = old["row"], old["precision"]
        mode = parent["precisions"].index(precision)
        count, variance, bias = information_floor(flags[mode, row], units[mode, row])
        potential = [possible(old["candidate"], old["reference_allowance"], variance, bias, e)
                     for e in parent["budgets"]]
        report["records"].append(dict(
            row=row, precision=precision, sampled_updates=count,
            squared_range_sum=str(variance), tail_bias_allowance=str(bias),
            candidate=old["candidate"], reference_allowance=old["reference_allowance"],
            possible=potential))
        summary = report["summary"].setdefault(str(precision), dict(
            rows=0, zero_reference_oracle_bonus=0, sampled_updates=0,
            possible=[0] * 4, actual_safe_nonzero=[0] * 4,
            deterministic_grs=[0] * 4, deterministic_tail8=[0] * 4))
        summary["rows"] += 1
        summary["sampled_updates"] += count
        summary["zero_reference_oracle_bonus"] += int(F(old["reference"]) == 0)
        for i, epsilon in enumerate(parent["budgets"]):
            summary["possible"][i] += int(potential[i])
            summary["actual_safe_nonzero"][i] += int(old["actual_relative_error"] is not None
                                                       and F(old["actual_relative_error"]) <= F(epsilon))
            summary["deterministic_grs"][i] += int(old["methods"]["tail_2"]["certified"][i])
            summary["deterministic_tail8"][i] += int(old["methods"]["tail_8"]["certified"][i])
    for summary in report["summary"].values():
        summary["optimistic_acceptance_ceiling_with_free_zero_bonus"] = [
            str(min(F(1), F(count + summary["zero_reference_oracle_bonus"], summary["rows"])))
            for count in summary["possible"]]
    report.update(status="complete", trajectories=len(report["records"]), decisions=1728)
    save_report(args.output / "report.json", report)
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
