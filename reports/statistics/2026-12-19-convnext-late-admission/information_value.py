"""Decompose FC2 oracle value under shared early layout and late observations."""

import argparse
from collections import defaultdict
import gzip
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile


LAYOUTS = ("raw", "packed_bf16", "e4m3_prefix")
WIDE, NARROW = ("wide", "narrow")


def row_costs(row, profile, divisor, cap):
    archived = row["profiles"]
    sample = archived[profile + ":packed_bf16"]
    costs = {}
    if 2560 <= cap:
        costs["raw", WIDE] = sample["static"]
    for layout in LAYOUTS[1:]:
        data = archived[f"{profile}:{layout}"]
        if data["capacity"] <= cap:
            costs[layout, WIDE] = data[WIDE]
            if row["exact"][divisor]:
                costs[layout, NARROW] = data[NARROW]
    return costs


def total(rows, layout, mode=None):
    if mode is not None:
        return sum(row.get((layout, mode), float("inf")) for row in rows)
    return sum(min(row.get((layout, action), float("inf")) for action in (WIDE, NARROW))
               for row in rows)


def decompose(rows, observations):
    classes = defaultdict(list)
    for row, observation in zip(rows, observations, strict=True):
        classes[observation].append(row)
    fixed = min((total(rows, layout, mode), layout, mode)
                for layout, mode in product(LAYOUTS, (WIDE, NARROW)))
    observed = min((sum(min(total(group, layout, mode) for mode in (WIDE, NARROW))
                        for group in classes.values()), layout)
                   for layout in LAYOUTS)
    late = min((total(rows, layout), layout) for layout in LAYOUTS)
    early = sum(min(row.values()) for row in rows)
    assert early <= late[0] <= observed[0] <= fixed[0]
    return dict(fixed=fixed, observed=observed, late=late, early=early)


def pilot_policy(rows, profile, divisor, layout):
    # The layout is fixed before the observation. Use the certificate as issued.
    ticks = {"free": 0, "serial": 0, "overlap": 0}
    for row in rows:
        mode = NARROW if row["pilot"][divisor] else WIDE
        assert mode == WIDE or row["exact"][divisor]
        data = row["profiles"][f"{profile}:{layout}"]
        for charge, prefix in (("free", ""), ("serial", "pilot_"), ("overlap", "overlap_")):
            ticks[charge] += data[prefix + mode]
    return ticks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        groups = json.loads(gzip.decompress(archive.read("admission.json.gz")))
    # Same K/N dimensions across rows. The only late feature here is the
    # archived certificate outcome. No row identifiers enter the partition.
    for profile, divisor in (("32:1:0:1", "128"), ("128:1:64:0", "32"),
                             ("256:1:64:0", "128"), ("256:8:64:0", "128")):
        for label in ("prior", "held"):
            rows = groups[label]
            costs = [row_costs(row, profile, divisor, 3072) for row in rows]
            result = decompose(costs, [row["pilot"][divisor] for row in rows])
            result["pilot"] = {layout: pilot_policy(rows, profile, divisor, layout)
                               for layout in LAYOUTS[1:]}
            if all(row["exact"][divisor] for row in rows):
                baseline = [row["profiles"][profile + ":packed_bf16"] for row in rows]
                assert all(row["static_narrow_capacity"] <= 3072 for row in baseline)
                result["fixed_narrow_if_early_discard_allowed"] = sum(row["static_narrow"] for row in baseline)
            print(label, profile, divisor, json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
