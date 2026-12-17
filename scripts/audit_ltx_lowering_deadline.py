"""Reweight archived, matched LTX convolution schedules at a fixed deadline."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = (ROOT / "reports/statistics"
           / "2026-12-17-ltx-banked-lowering-schedule/evidence.zip")
DIRECT = "direct-im2col"
WINOGRAD = "spatial-f2"


def load():
    index = json.loads(ARCHIVE.with_name("index.json").read_text())
    artifact = next(item for item in index["files"] if item["archive"] == ARCHIVE.name)
    source = ARCHIVE.read_bytes()
    assert (len(source), sha256(source).hexdigest()) == (artifact["bytes"], artifact["sha256"])
    with ZipFile(ARCHIVE) as archive:
        return json.loads(gzip.decompress(archive.read("report.json.gz")))


def variants(item, cap, placement):
    result = {
        order: item["credit_series"][f"{order}/1/4/{placement}"][str(cap)]
        for order in ("panel-major", "tile-major")
    }
    result.update({
        f"weight-major/{width}": case
        for width, case in item["reuse_series"][f"1/4/{placement}/{cap}"].items()
    })
    return result


def compare(direct, winograd):
    direct_deadline = min(case["last_spatial_group"] for case in direct.values())
    feasible_wino = {name: case for name, case in winograd.items()
                     if case["last_spatial_group"] <= direct_deadline}
    if not feasible_wino:
        return dict(deadline=direct_deadline, status="miss")
    feasible_direct = {name: case for name, case in direct.items()
                       if case["last_spatial_group"] == direct_deadline}
    direct_name = min(feasible_direct, key=lambda name: feasible_direct[name]["rhs_bytes"])
    wino_name = min(feasible_wino, key=lambda name: feasible_wino[name]["rhs_bytes"])
    d, w = feasible_direct[direct_name], feasible_wino[wino_name]
    for cases in (feasible_direct, feasible_wino):
        for key in ("array_lhs_bytes", "inverse_vector_adds", "fp32_return_bytes"):
            assert len({case[key] for case in cases.values()}) == 1
        assert all(case["array_lhs_bytes"] % 256 == 0 for case in cases.values())
    assert d["completed_spatial_vectors"] == w["completed_spatial_vectors"]
    saved_issues = (d["array_lhs_bytes"] - w["array_lhs_bytes"]) // 256
    added_rhs = w["rhs_bytes"] - d["rhs_bytes"]
    added_return = w["fp32_return_bytes"] - d["fp32_return_bytes"]
    added_inverse = w["inverse_vector_adds"] - d["inverse_vector_adds"]
    return dict(deadline=direct_deadline, finish=w["last_spatial_group"], status="fits",
                d_order=direct_name, w_order=wino_name, saved_issues=saved_issues,
                added_rhs=added_rhs, added_return=added_return, added_inverse=added_inverse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the per-call comparisons as JSON.")
    args = parser.parse_args()
    report = load()
    schedules = defaultdict(dict)
    for item in report["schedules"]:
        if (item["layout"], item["ports"], item["write_gap"]) == ("aligned", "split", 1):
            schedules[item["operator"]][item["mode"], item["prep_pitch"]] = item
    assert len(schedules) == 45
    assert all(set(items) == {(DIRECT, 1), (WINOGRAD, 1), (WINOGRAD, 4)}
               for items in schedules.values())
    eligible = Counter()
    direct_only = Counter()
    for sample in report["norm_quality"]:
        def valid(mode):
            region = sample["modes"][mode]
            return region["sse"] * 128**2 <= region["reference_energy"]
        eligible[sample["operator"]] += valid(DIRECT) and valid(WINOGRAD)
        direct_only[sample["operator"]] += valid(DIRECT) and not valid(WINOGRAD)
    assert sum(eligible.values()) == 85 and sum(direct_only.values()) == 17
    profiles = []
    for pitch, cap, placement in product((1, 4), (2**14, 2**16, 2**21), ("local", "external")):
        tally = Counter()
        thresholds = []
        for operator, items in sorted(schedules.items()):
            d = variants(items[DIRECT, 1], cap, placement)
            w = variants(items[WINOGRAD, pitch], cap, placement)
            result = compare(d, w)
            profiles.append(dict(pitch=pitch, cap=cap, placement=placement, operator=operator,
                                 both_pass_norm=eligible[operator], **result))
            tally[result["status"]] += 1
            if result["status"] == "fits":
                tally["both_pass_norm_and_fits"] += eligible[operator]
                if result["saved_issues"] > 0:
                    tally["fewer_issues"] += 1
                    thresholds.append(Fraction(result["added_rhs"], result["saved_issues"]))
                else:
                    tally["no_issue_saving"] += 1
        display = tuple(map(str, (min(thresholds), median(thresholds), max(thresholds)))) if thresholds else ()
        print(pitch, cap, placement, dict(tally), "rhs bytes per avoided issue min/median/max", display)
    print("operator 1:")
    for row in profiles:
        if row["operator"] == 1:
            print(row)
    if args.output is not None:
        args.output.write_text(json.dumps(profiles, indent=2) + "\n")


if __name__ == "__main__":
    main()
