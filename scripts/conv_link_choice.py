"""Compare link presets with different information at their selection point."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-link-choice-20261216/protocol.json"
INPUT = ROOT / "reports/statistics/2026-12-16-conv-arbitrated-link/evidence.zip"
PATHS = ("direct", "external", "local", "alternating_external", "alternating_local")


def load_records(calendars):
    with ZipFile(INPUT) as archive:
        cases = json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]
    records = {}
    for case in cases:
        calendar, token, capacity, rates = case["setting"]
        if calendar not in calendars:
            continue
        cohort = (tuple(map(tuple, case["key"])), case["family"])
        hardware = token, capacity, tuple(rates)
        for path, state in zip(PATHS, case["paths"], strict=True):
            target = records.setdefault((cohort, hardware, path), {})
            assert calendar not in target
            target[calendar] = (Fraction(*state["drift"]), state["first"][-1][-1], Fraction(*state["floor"]))
    rows = []
    for (cohort, hardware, path), options in records.items():
        assert set(options) == set(calendars)
        rows.append({"cohort": cohort, "hardware": hardware, "path": path, "options": options,
                     "steady": min(value[0] for value in options.values()),
                     "startup": min(value[1] for value in options.values())})
    return rows


def encode(value):
    return [value.numerator, value.denominator]


def choose_class(rows, calendars):
    def objective(calendar):
        ratios = [row["options"][calendar][0] / row["steady"] for row in rows]
        return max(ratios), sum(ratios), calendars.index(calendar)

    return min(calendars, key=objective)


def compiled_selection(rows, features, calendars, held_out):
    partitions = defaultdict(list)
    for row in rows:
        label = tuple(row[feature] for feature in features)
        partitions[label].append(row)
    selection = []
    cache = {}
    for row in rows:
        label = tuple(row[feature] for feature in features)
        omitted = row["cohort"] if held_out else None
        key = label, omitted
        if key not in cache:
            eligible = [other for other in partitions[label] if other["cohort"] != omitted]
            cache[key] = choose_class(eligible, calendars)
        selection.append(cache[key])
    return selection


def summarize(rows, chosen):
    steady, startup = [], []
    for row, calendar in zip(rows, chosen, strict=True):
        period, drained, _ = row["options"][calendar]
        steady.append(period / row["steady"])
        startup.append(Fraction(drained, row["startup"]))
    return {"worst_steady": encode(max(steady)), "mean_steady": encode(sum(steady) / len(rows)),
            "worst_startup": encode(max(startup)), "matches_steady": steady.count(1),
            "matches_startup": startup.count(1), "calendar_counts": Counter(chosen),
            "worst_steady_witness": steady.index(max(steady))}


def study(rows, spec):
    calendars = spec["shared_calendars"]
    all_choices = {"work_floor": [min(calendars, key=lambda cal: (row["options"][cal][2], calendars.index(cal)))
                                 for row in rows]}
    for name, features in spec["input_classes"].items():
        all_choices[name] = compiled_selection(rows, features, calendars, held_out=False)
        all_choices[name + "_heldout"] = compiled_selection(rows, features, calendars, held_out=True)
    return {name: {"selection": choices, "scores": summarize(rows, choices)} for name, choices in all_choices.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    rows = load_records(spec["shared_calendars"])
    report = {"protocol_sha256": sha256(raw).hexdigest(), "input_sha256": sha256(INPUT.read_bytes()).hexdigest(),
              "rows": [[row["cohort"], row["hardware"], row["path"]] for row in rows], "controls": study(rows, spec)}
    target.mkdir(parents=True, exist_ok=False)
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(f"Compared link choices over {len(rows)} matched cases", flush=True)


if __name__ == "__main__":
    main()
