"""Reanalyse frozen interval evidence for exact joint observation and masking."""

import argparse
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import io
import json
from pathlib import Path
import platform
import subprocess
import zipfile

from quantized_observation_fibres import constant_box, encode, joint_certificate
from word_interval_envelopes import power

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-13-word-interval-envelopes"
FILES = ("scripts/quantized_observation_fibres.py", "scripts/probe_quantized_observation_fibres.py",
         "scripts/audit_quantized_observation_fibres.py", "tests/test_quantized_observation_fibres.py",
         ".github/workflows/quantized-observation-fibres.yml", "scripts/word_interval_envelopes.py",
         "scripts/research_log_capsule.py")


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def inputs():
    manifest = json.loads((PARENT / "manifest.json").read_text())
    data = (PARENT / "evidence.zip").read_bytes()
    assert sha256(data).hexdigest() == manifest["capsule"]["sha256"] == "9c7eb0f517102e63c5e8b5527af45227928e0c9ada5bc49d6521fb45d337dc72"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    for name, metadata in manifest["capsule_members"].items():
        assert len(members[name]) == metadata["bytes"] and sha256(members[name]).hexdigest() == metadata["sha256"]
    return manifest, members


def all_boxes(members):
    for kind, dimension, name in (("scalar", 1, "scalars.csv"), ("pair", 2, "pairs.csv")):
        for index, row in enumerate(csv.DictReader(io.StringIO(members[name].decode()))):
            box = [[int(row[f"l{i}"]), int(row[f"u{i}"])] for i in range(dimension)]
            yield kind, index, row["format"], int(row["q"]), box, F(row["error"]), F(row["real"])
    for index, row in enumerate(json.loads(members["triples.json"])):
        yield "triple", index, row["format"], row["q"], row["box"], F(row["literal"]), F(row["real"])


def delta(domain):
    return power(domain["minimum"] - domain["precision"] + 1)


def integral(value):
    assert value.denominator == 1
    return value.numerator


def point_outputs(formats, originals):
    points = []
    for original in originals:
        domain = formats[original["format"]]
        unit = delta(domain)
        values = tuple(domain["units"][i] * unit for i in original["indices"])
        result = encode(values, original["q"])
        record = dict(header=result.header, decoded_units=[integral(x / unit) for x in result.decoded],
                      error_units=integral(result.error / unit))
        assert record["header"] == original["cover"] and record["error_units"] == original["error_units"]
        points.append(record)
    assert len(points) == 5946
    return points


def write_boxes(path, members, formats, originals, points):
    lookup = {(row["format"], row["q"], tuple(row["indices"])): i for i, row in enumerate(originals)}
    counts = dict(boxes=0, source_occurrences=0, constant_data=0, strict_finite_gaps=0,
                  gaps_with_constant_data=0, policy_queries=0, policy_certificates=0, point_boxes=0)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("kind", "row", "literal_constant", "compiled_constant", "finite_gap", "anchor_point",
                         "budgets", "literal_masks", "finite_masks", "real_masks", "compiled_masks", "modes", "payload_refs"))
        for kind, index, name, bound, box, finite, real in all_boxes(members):
            domain, unit = formats[name], delta(formats[name])
            ids = [lookup[name, bound, tuple(state)] for state in product(*(range(lo, hi + 1) for lo, hi in box))]
            first = ids[0]
            image = tuple(points[first]["decoded_units"])
            literal_constant = all(tuple(points[i]["decoded_units"]) == image for i in ids)
            maximum = max(points[i]["error_units"] for i in ids)
            assert maximum * unit == finite
            intervals = [(domain["units"][lo] * unit, domain["units"][hi] * unit) for lo, hi in box]
            compiled = constant_box(intervals, bound)
            assert compiled.constant == literal_constant
            if compiled.constant:
                assert tuple(integral(x / unit) for x in compiled.decoded) == image
                assert compiled.header == points[first]["header"]
                assert compiled.error == finite == real
            budgets = sorted({F(0), F(maximum, 2), F(maximum)})
            masks = [[], [], [], []]
            modes, references = [], []
            point = len(ids) == 1
            for budget in budgets:
                def observation(identifier):
                    record, source = points[identifier], originals[identifier]
                    if record["error_units"] <= budget:
                        return "low", tuple(record["decoded_units"])
                    return "exact", tuple(domain["units"][i] for i in source["indices"])
                target = observation(first)
                truth = all(observation(i) == target for i in ids)
                finite_accept = point or (literal_constant and finite <= budget * unit)
                real_accept = point or (literal_constant and real <= budget * unit)
                result = joint_certificate(intervals, bound, budget * unit)
                assert truth == finite_accept == real_accept == result.certified
                if result.certified:
                    assert (result.mode, tuple(integral(x / unit) for x in result.decoded)) == target
                    modes.append("L" if result.mode == "low" else "H")
                    references.append(("q" if result.mode == "low" else "r") + str(first))
                else:
                    modes.append("-")
                    references.append("-")
                for values, flag in zip(masks, (truth, finite_accept, real_accept, result.certified), strict=True):
                    values.append(str(int(flag)))
                counts["policy_queries"] += 1
                counts["policy_certificates"] += truth
            gap = finite < real
            writer.writerow((kind, index, int(literal_constant), int(compiled.constant), int(gap), first, len(budgets),
                             *("".join(mask) for mask in masks), "".join(modes), ";".join(references)))
            counts["boxes"] += 1
            counts["source_occurrences"] += len(ids)
            counts["constant_data"] += literal_constant
            counts["strict_finite_gaps"] += gap
            counts["gaps_with_constant_data"] += gap and literal_constant
            counts["point_boxes"] += point
    assert counts["boxes"] == 53500 and counts["source_occurrences"] == 1582520
    assert counts["gaps_with_constant_data"] == 0
    return counts


def fibres(formats, originals, points):
    partition = {}
    for index, (original, observed) in enumerate(zip(originals, points, strict=True)):
        key = (original["format"], original["q"], len(original["indices"]), tuple(observed["decoded_units"]))
        partition.setdefault(key, []).append(index)
    groups, queries = [], 0
    for (name, bound, dimension, image), ids in sorted(partition.items()):
        unit, domain = delta(formats[name]), formats[name]
        header = points[ids[0]]["header"]
        assert all(points[i]["header"] == header for i in ids)
        count = 0
        for left, right in combinations(ids, 2):
            a = [domain["units"][i] for i in originals[left]["indices"]]
            b = [domain["units"][i] for i in originals[right]["indices"]]
            for numerator in (1, 2, 3):
                values = tuple(((4 - numerator) * x + numerator * y) * unit / 4 for x, y in zip(a, b, strict=True))
                result = encode(values, bound)
                assert result.header == header and tuple(integral(x / unit) for x in result.decoded) == image
                assert result.error <= max(points[left]["error_units"], points[right]["error_units"]) * unit
                count += 1
        groups.append(dict(format=name, q=bound, dimension=dimension, points=ids, header=header,
                           weights=[1, 2, 3], pair_domain="unordered-distinct",
                           output_rle=dict(ref=ids[0], count=count)))
        queries += count
    assert sum(len(group["points"]) for group in groups) == 5946
    return groups, queries


def record(values, positive, negative=None):
    result = encode(list(map(F, values)), positive, negative)
    return dict(source=list(values), header=result.header, decoded=list(map(str, result.decoded)), error=str(result.error))


def controls():
    even = [record(values, 2) for values in (("5/8", "9/8"), ("3/4", "3/4"), ("11/16", "15/16"))]
    asymmetric = [record(values, 127, 128) for values in
                  (("-127/2", "-257/4"), ("-255/4", "-255/4"), ("-509/8", "-64"))]
    assert even[0]["decoded"] == even[1]["decoded"] != even[2]["decoded"]
    assert asymmetric[0]["decoded"] == asymmetric[1]["decoded"] != asymmetric[2]["decoded"]
    assert all(F(row["error"]) <= F(3, 8) for row in even)
    assert all(F(row["error"]) <= F(1, 2) for row in asymmetric)
    ema = [record(values, 7) for values in (("1",), ("129/128",))]
    assert ema[0]["decoded"] == ema[1]["decoded"]
    rejected = False
    try:
        constant_box([(F(0), F(1))], 2)
    except ValueError:
        rejected = True
    assert rejected
    return dict(even=dict(bounds=[2, 2], tolerance="3/8", rows=even),
                asymmetric=dict(bounds=[127, 128], tolerance="1/2", rows=asymmetric),
                ema=dict(rows=ema, tolerance="1/8", states=["1/2", "129/256"], threshold="257/512", predicates=[False, True]),
                compiled_even_rejected=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status="started", revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  python=platform.python_version(), sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  general_theorem_executed=False, hardware_energy=False, simulator_speedup=False, neural_quality=False)
    save(output / "report.json", report)
    try:
        parent, members = inputs()
        binding = dict(parent_source=parent["source_revision"], parent_run=parent["run_id"], capsule=parent["capsule"],
                       files={name: dict(path=str((PARENT / name).relative_to(ROOT)), bytes=(PARENT / name).stat().st_size,
                                        sha256=sha256((PARENT / name).read_bytes()).hexdigest()) for name in ("evidence.zip", "manifest.json")},
                       midpoint_representation="All unordered group pairs at 1/4,1/2,3/4; actual output/header RLE refs; exact errors from stored source-minus-output.")
        save(output / "input.json", binding)
        formats = json.loads(members["formats.json"])
        originals = json.loads(members["oracle.json"])["point_records"]
        points = point_outputs(formats, originals)
        save(output / "points.json", points)
        counts = write_boxes(output / "boxes.csv", members, formats, originals, points)
        groups, midpoint_queries = fibres(formats, originals, points)
        save(output / "fibres.json", groups)
        save(output / "controls.json", controls())
        report.update(status="passed", counts=counts, point_records=len(points), fibre_groups=len(groups),
                      midpoint_queries=midpoint_queries,
                      table_hashes={name: sha256((output / name).read_bytes()).hexdigest()
                                    for name in ("input.json", "points.json", "boxes.csv", "fibres.json", "controls.json")})
    except Exception as error:
        report.update(status="failed", failure=repr(error))
        raise
    finally:
        save(output / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
