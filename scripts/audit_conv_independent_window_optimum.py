"""Audit the exact per-window optima and the cost of requiring shared decisions."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from audit_conv_budgeted_issues import block_inputs, round_independently
from audit_conv_shared_source_decisions import box_support
from audit_conv_shared_spatial_residual import provenance


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-independent-window-optimum-20261216/protocol.json"


def pinned_json(spec, field):
    payload = (ROOT / spec[field]).read_bytes()
    assert sha256(payload).hexdigest() == spec[f"{field}_sha256"]
    return json.loads(payload)


def pinned_capsule(spec, field):
    path = ROOT / spec[field]
    assert sha256(path.read_bytes()).hexdigest() == spec[f"{field}_sha256"]
    with zipfile.ZipFile(path) as archive:
        return json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]


def independent_constraints(records, limits):
    sums = [(0,) * len(records[0])]
    for position, row in enumerate(records):
        for first in range(1 << position):
            sums.append(tuple(a + b for a, b in zip(sums[first], row, strict=True)))
    return [
        [mask for mask, values in enumerate(sums)
         if all(values[field] <= cut for field, cut in bound)]
        for bound in limits
    ]


def recompute(case, raw, outputs, size, chosen):
    columns = [[] for _ in range(4)]
    heads = [[0] * outputs for _ in range(4)]
    for block, (row, kernel, inverse) in enumerate(block_inputs(raw, outputs, case["family"], "im2col")):
        site, tap = divmod(block, 9)
        assert site == inverse.index(1)
        header, error = round_independently(row, case["bits"])
        assert header == case["records"][block]["header"]
        record = []
        for output, aligned in enumerate(kernel):
            heads[site][output] += box_support(row, aligned, size)[1]
            lower, upper = box_support(error, aligned, size)
            actual = 2 * sum(a * b for a, b in zip(error, aligned, strict=True))
            assert actual == case["records"][block]["error"][4 * output + site]
            record.extend((upper, -lower, actual, -actual))
        assert len(columns[site]) == tap
        columns[site].append(record)

    total = {(scope, policy): 0 for scope in chosen for policy in ("safe", "realized")}
    for site, rows in enumerate(columns):
        names = []
        limits = []
        for scope in chosen:
            receiver, multiplier = scope.split("/")
            multiplier = int(multiplier)
            tolerance = case["amplitude"] // multiplier
            for policy, offset, base in (("safe", 0, heads[site]),
                                         ("realized", 2, case["reference"][site::4])):
                cuts = []
                for output, value in enumerate(base):
                    bias = 0 if receiver == "relu" else -case["reference"][4 * output + 1]
                    z = value + bias
                    cuts.append((4 * output + offset, tolerance - min(z, 0)))
                    if z * multiplier > case["amplitude"]:
                        cuts.append((4 * output + offset + 1, tolerance))
                names.append((scope, policy))
                limits.append(cuts)
        feasible = independent_constraints(rows, limits)
        for key, masks in zip(names, feasible, strict=True):
            scope, mode = key
            witness = chosen[scope][mode]["masks"][site]
            assert witness in masks
            optimum = max(mask.bit_count() for mask in masks)
            assert witness.bit_count() == optimum
            total[key] += optimum
    for (scope, mode), count in total.items():
        assert chosen[scope][mode]["copies"] == count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    owner_spec = pinned_json(spec, "owner_protocol")
    spatial = pinned_json(owner_spec, "spatial_protocol")
    source, expected, raw, _, _ = provenance(spatial)
    owners = pinned_capsule(spec, "owner_evidence")
    audit = {mode: Counter() for mode in ("safe", "realized")}
    int8 = {mode: Counter() for mode in audit}
    witnesses = {mode: None for mode in audit}
    direct = [case for case in expected if case["path"] == "im2col"]
    for case, owner, row in zip(direct, owners, report["cases"], strict=True):
        assert all(case[field] == owner[field] == row[field]
                   for field in ("key", "bits", "family", "path"))
        assert set(row["choices"]) == set(owner["selected"])
        recompute(case, raw[tuple(case["key"])], source["active_outputs"],
                  owner_spec["range_lanes"], row["choices"])
        for scope, policies in row["choices"].items():
            for mode, option in policies.items():
                coherent = owner["selected"][scope][mode]["copies"]
                independent = option["copies"]
                extra = independent - coherent
                assert extra >= 0
                counts = audit[mode]
                counts["settings"] += 1
                counts["strict_sharing_penalty"] += extra > 0
                counts["lost_narrow_issues"] += extra
                witness = witnesses[mode]
                if extra and (witness is None or extra > witness["lost"]):
                    witnesses[mode] = dict(key=case["key"], family=case["family"], bits=case["bits"],
                                           scope=scope, lost=extra, independent=independent,
                                           coherent=coherent)
                if case["bits"] == 8 and scope == "relu/64":
                    int8[mode]["coherent"] += 72 - coherent
                    int8[mode]["independent"] += 72 - independent
    result = dict(cases=len(direct), policies=audit, int8_relu_64_issues=int8, witnesses=witnesses)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
