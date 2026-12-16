"""Verify exact calendar regret and keep held-out cohorts out of compilation."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from conv_link_choice import INPUT, PROTOCOL, load_records


def index_groups(rows, features):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[tuple(row[signal] for signal in features)].append(i)
    return list(groups.values())


def lookup(rows, calendars, trained):
    conditions = {}
    for choice, cal in enumerate(calendars):
        relative = [rows[i]["options"][cal][0] / rows[i]["steady"] for i in trained]
        conditions[cal] = (max(relative), sum(relative), choice)
    cap = min(score[0] for score in conditions.values())
    cheapest = min(score[1] for score in conditions.values() if score[0] == cap)
    return next(candidate for candidate in calendars if conditions[candidate][:2] == (cap, cheapest))


def audit_selection(rows, calendars, controls, classes):
    for row, choice in zip(rows, controls["work_floor"]["selection"], strict=True):
        floor = min(row["options"][cal][2] for cal in calendars)
        assert choice == next(cal for cal in calendars if row["options"][cal][2] == floor)
    for name, signals in classes.items():
        for indices in index_groups(rows, signals):
            fixed = lookup(rows, calendars, indices)
            partitions = defaultdict(list)
            for index in indices:
                assert controls[name]["selection"][index] == fixed
                partitions[rows[index]["cohort"]].append(index)
            for validation in partitions.values():
                training = sorted(set(indices) - set(validation))
                assert training and all(rows[i]["cohort"] != rows[validation[0]]["cohort"] for i in training)
                steady = lookup(rows, calendars, training)
                assert all(controls[name + "_heldout"]["selection"][index] == steady for index in validation)


def audit_totals(rows, record):
    scores = record["scores"]
    selection = record["selection"]
    ratios = [[] for _ in range(2)]
    for row, picked in zip(rows, selection, strict=True):
        rate, finish, _ = row["options"][picked]
        ratios[0].append(rate / min(state[0] for state in row["options"].values()))
        ratios[1].append(Fraction(finish, min(state[1] for state in row["options"].values())))
    for key, values in zip(("steady", "startup"), ratios, strict=True):
        assert Fraction(*scores["worst_" + key]) == max(values)
        assert scores["matches_" + key] == sum(value == 1 for value in values)
    assert scores["calendar_counts"] == Counter(selection)
    assert Fraction(*scores["mean_steady"]) * len(rows) == sum(ratios[0])
    assert scores["worst_steady_witness"] == ratios[0].index(max(ratios[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    records = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert records["protocol_sha256"] == sha256(raw).hexdigest()
    assert records["input_sha256"] == sha256(INPUT.read_bytes()).hexdigest()
    rows = load_records(spec["shared_calendars"])
    keys = [[row["cohort"], row["hardware"], row["path"]] for row in rows]
    assert records["rows"] == json.loads(json.dumps(keys))
    controls = records["controls"]
    assert set(controls) == {"work_floor", *spec["input_classes"], *(name + "_heldout" for name in spec["input_classes"])}
    audit_selection(rows, spec["shared_calendars"], controls, spec["input_classes"])
    for control in controls.values():
        audit_totals(rows, control)
    counts = {"service_cases": len(rows), "controls": len(controls), "checked_choices": len(rows) * len(controls)}
    output = {"counts": counts, "totals": {key: value["scores"] for key, value in controls.items()}}
    (target / "audit.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
