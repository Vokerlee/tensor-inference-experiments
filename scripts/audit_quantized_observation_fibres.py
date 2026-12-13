"""Independent integer replay of joint policy images and complete fibre pairs."""

import argparse
import copy
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product, zip_longest
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-13-word-interval-envelopes"


def binary(exponent):
    return F(2) ** exponent


def read(path):
    return json.loads(path.read_text())


def load_parent(binding):
    manifest = read(PARENT / "manifest.json")
    assert binding["parent_source"] == manifest["source_revision"] == "40139979d5777003b2e24fc39d0110266fa2c53a"
    assert binding["parent_run"] == manifest["run_id"] == 49087325805
    assert binding["capsule"] == manifest["capsule"]
    for metadata in binding["files"].values():
        data = (ROOT / metadata["path"]).read_bytes()
        assert len(data) == metadata["bytes"] and sha256(data).hexdigest() == metadata["sha256"]
    capsule = (PARENT / "evidence.zip").read_bytes()
    assert sha256(capsule).hexdigest() == manifest["capsule"]["sha256"] == "9c7eb0f517102e63c5e8b5527af45227928e0c9ada5bc49d6521fb45d337dc72"
    with zipfile.ZipFile(io.BytesIO(capsule)) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    assert set(members) == set(manifest["capsule_members"])
    for name, metadata in manifest["capsule_members"].items():
        assert len(members[name]) == metadata["bytes"] and sha256(members[name]).hexdigest() == metadata["sha256"]
    return members


def replay(numerators, positive, negative, base_exponent):
    """Use explicit integer covering inequalities, quotient, residue and parity."""
    if not any(numerators):
        return None, list(numerators), 0
    k = max(abs(x).bit_length() for x in numerators) - min(positive, negative).bit_length()
    def covered(exponent):
        for value in numerators:
            bound = positive if value >= 0 else negative
            if exponent >= 0:
                if abs(value) > bound << exponent:
                    return False
            elif abs(value) << -exponent > bound:
                return False
        return True
    while not covered(k):
        k += 1
    while covered(k - 1):
        k -= 1
    result = []
    for value in numerators:
        if k < 0:
            rounded = value
        else:
            step = 1 << k
            quotient, residue = divmod(abs(value), step)
            quotient += residue * 2 > step or (residue * 2 == step and quotient % 2 == 1)
            rounded = quotient * step * (-1 if value < 0 else 1)
        result.append(rounded)
    return base_exponent + k, result, max(abs(x - y) for x, y in zip(numerators, result, strict=True))


def point_truth(formats, originals):
    points = []
    for row in originals:
        domain = formats[row["format"]]
        values = [domain["units"][i] for i in row["indices"]]
        exponent = domain["minimum"] - domain["precision"] + 1
        header, decoded, error = replay(values, row["q"], row["q"], exponent)
        assert header == row["cover"] and error == row["error_units"]
        points.append(dict(header=header, decoded_units=decoded, error_units=error))
    assert len(points) == 5946
    return points


def cases(members):
    for kind, dimension, name in (("scalar", 1, "scalars.csv"), ("pair", 2, "pairs.csv")):
        rows = csv.DictReader(io.StringIO(members[name].decode()))
        for ordinal, row in enumerate(rows):
            bounds = [[int(row[f"l{i}"]), int(row[f"u{i}"])] for i in range(dimension)]
            yield kind, ordinal, row["format"], int(row["q"]), bounds, F(row["error"]), F(row["real"])
    for ordinal, row in enumerate(json.loads(members["triples.json"])):
        yield "triple", ordinal, row["format"], row["q"], row["box"], F(row["literal"]), F(row["real"])


def check_box(row, specification, formats, originals, points, lookup):
    kind, ordinal, name, bound, box, finite, real = specification
    assert row["kind"] == kind and int(row["row"]) == ordinal
    domain = formats[name]
    unit = binary(domain["minimum"] - domain["precision"] + 1)
    identifiers = [lookup[name, bound, tuple(state)] for state in product(*(range(lo, hi + 1) for lo, hi in box))]
    first = identifiers[0]
    assert int(row["anchor_point"]) == first
    image = tuple(points[first]["decoded_units"])
    data_constant = all(tuple(points[i]["decoded_units"]) == image for i in identifiers)
    assert row["literal_constant"] == row["compiled_constant"] == str(int(data_constant))
    maximum = max(points[i]["error_units"] for i in identifiers)
    assert maximum * unit == finite and real >= finite
    gap = finite < real
    assert row["finite_gap"] == str(int(gap)) and not (gap and data_constant)
    if data_constant:
        assert finite == real
    budgets = sorted({F(0), F(maximum, 2), F(maximum)})
    assert int(row["budgets"]) == len(budgets)
    mask, modes, references = [], [], []
    for budget in budgets:
        observations = set()
        for identifier in identifiers:
            point = points[identifier]
            if point["error_units"] <= budget:
                observations.add(("low", tuple(point["decoded_units"])))
            else:
                observations.add(("exact", tuple(domain["units"][i] for i in originals[identifier]["indices"])))
        constant = len(observations) == 1
        point_box = len(identifiers) == 1
        assert constant == (point_box or (data_constant and finite <= budget * unit))
        assert constant == (point_box or (data_constant and real <= budget * unit))
        mask.append(str(int(constant)))
        if constant:
            mode, _ = next(iter(observations))
            modes.append("L" if mode == "low" else "H")
            references.append(("q" if mode == "low" else "r") + str(first))
        else:
            modes.append("-")
            references.append("-")
    for key in ("literal_masks", "finite_masks", "real_masks", "compiled_masks"):
        assert row[key] == "".join(mask), key
    assert row["modes"] == "".join(modes) and row["payload_refs"] == ";".join(references)
    return dict(boxes=1, source_occurrences=len(identifiers), constant_data=int(data_constant), strict_finite_gaps=int(gap),
                gaps_with_constant_data=0, policy_queries=len(budgets), policy_certificates=mask.count("1"), point_boxes=int(len(identifiers) == 1))


def partitions(originals, points):
    result = {}
    for index, (source, point) in enumerate(zip(originals, points, strict=True)):
        key = source["format"], source["q"], len(source["indices"]), tuple(point["decoded_units"])
        result.setdefault(key, []).append(index)
    return sorted(result.items())


def check_group(group, specification, formats, originals, points):
    (name, bound, dimension, decoded), identifiers = specification
    header = points[identifiers[0]]["header"]
    assert group == dict(format=name, q=bound, dimension=dimension, points=identifiers, header=header,
                         weights=[1, 2, 3], pair_domain="unordered-distinct",
                         output_rle=dict(ref=identifiers[0], count=3 * len(identifiers) * (len(identifiers) - 1) // 2))
    assert all(points[i]["header"] == header for i in identifiers)
    domain = formats[name]
    base = domain["minimum"] - domain["precision"] - 1
    checked = 0
    for left, right in combinations(identifiers, 2):
        a = [domain["units"][i] for i in originals[left]["indices"]]
        b = [domain["units"][i] for i in originals[right]["indices"]]
        for weight in (1, 2, 3):
            values = [(4 - weight) * x + weight * y for x, y in zip(a, b, strict=True)]
            actual_header, actual, error = replay(values, bound, bound, base)
            assert actual_header == header and actual == [4 * x for x in decoded]
            assert error <= 4 * max(points[left]["error_units"], points[right]["error_units"])
            checked += 1
    return checked


def check_controls(control):
    configurations = (
        ("even", 2, 2, -4, ((10, 18), (12, 12), (11, 15)), F(3, 8)),
        ("asymmetric", 127, 128, -3, ((-508, -514), (-510, -510), (-509, -512)), F(1, 2)),
    )
    for name, positive, negative, base, sources, tolerance in configurations:
        section = control[name]
        assert section["bounds"] == [positive, negative] and F(section["tolerance"]) == tolerance
        assert len(section["rows"]) == 3
        images = []
        for row, values in zip(section["rows"], sources, strict=True):
            header, decoded, error = replay(values, positive, negative, base)
            assert list(map(F, row["source"])) == [x * binary(base) for x in values]
            assert row["header"] == header and list(map(F, row["decoded"])) == [x * binary(base) for x in decoded]
            assert F(row["error"]) == error * binary(base) <= tolerance
            images.append(decoded)
        assert images[0] == images[1] != images[2]
    assert control["compiled_even_rejected"] is True
    ema = control["ema"]
    assert len(ema["rows"]) == 2 and F(ema["tolerance"]) == F(1, 8)
    for row, value in zip(ema["rows"], (128, 129), strict=True):
        header, decoded, error = replay([value], 7, 7, -7)
        assert list(map(F, row["source"])) == [F(value, 128)] and row["header"] == header
        assert list(map(F, row["decoded"])) == [F(x, 128) for x in decoded]
        assert F(row["error"]) == F(error, 128) <= F(1, 8)
    states = [F(1, 2), F(129, 256)]
    assert list(map(F, ema["states"])) == states and F(ema["threshold"]) == F(257, 512)
    assert [value >= F(257, 512) for value in states] == ema["predicates"] == [False, True]


def rejected(function):
    try:
        function()
    except (AssertionError, ValueError):
        return
    raise AssertionError("Corrupt evidence accepted")


def require(value):
    assert value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report, binding = read(directory / "report.json"), read(directory / "input.json")
    assert report["status"] == "passed" and report["revision"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert len(report["sources"]) == 7
    for name, digest in report["sources"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    for name, digest in report["table_hashes"].items():
        assert sha256((directory / name).read_bytes()).hexdigest() == digest
    assert all(report[key] is False for key in ("general_theorem_executed", "hardware_energy", "simulator_speedup", "neural_quality"))
    members = load_parent(binding)
    formats = json.loads(members["formats.json"])
    originals = json.loads(members["oracle.json"])["point_records"]
    points = point_truth(formats, originals)
    assert points == read(directory / "points.json")
    point_bytes = (json.dumps(points, separators=(",", ":")) + "\n").encode()
    assert sha256(point_bytes).hexdigest() == sha256((directory / "points.json").read_bytes()).hexdigest()
    lookup = {(row["format"], row["q"], tuple(row["indices"])): i for i, row in enumerate(originals)}
    with (directory / "boxes.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    counts = {key: 0 for key in report["counts"]}
    specifications = list(cases(members))
    for row, specification in zip_longest(rows, specifications):
        assert row is not None and specification is not None
        checked = check_box(row, specification, formats, originals, points, lookup)
        for key, value in checked.items():
            counts[key] += value
    assert counts == report["counts"] and (counts["boxes"], counts["source_occurrences"], counts["gaps_with_constant_data"]) == (53480, 1582520, 0)
    groups, expected = read(directory / "fibres.json"), partitions(originals, points)
    midpoint_queries = 0
    for group, specification in zip_longest(groups, expected):
        assert group is not None and specification is not None
        midpoint_queries += check_group(group, specification, formats, originals, points)
    assert len(groups) == report["fibre_groups"] and midpoint_queries == report["midpoint_queries"]
    control = read(directory / "controls.json")
    check_controls(control)
    bad_row = dict(rows[0], compiled_masks=("0" if rows[0]["compiled_masks"][0] == "1" else "1") + rows[0]["compiled_masks"][1:])
    rejected(lambda: check_box(bad_row, specifications[0], formats, originals, points, lookup))
    bad_points = copy.deepcopy(points)
    bad_points[0]["decoded_units"][0] += 1
    rejected(lambda: require(bad_points == point_truth(formats, originals)))
    index = next(i for i, group in enumerate(groups) if len(group["points"]) > 1)
    bad_group = copy.deepcopy(groups[index])
    bad_group["points"].pop()
    rejected(lambda: check_group(bad_group, expected[index], formats, originals, points))
    bad_control = copy.deepcopy(control)
    bad_control["even"]["rows"][2]["decoded"] = bad_control["even"]["rows"][0]["decoded"]
    rejected(lambda: check_controls(bad_control))
    imports = dict(core="quantized_observation_fibres" in sys.modules, probe="probe_quantized_observation_fibres" in sys.modules,
                   old_quantizer_helpers=any(name in sys.modules for name in ("word_interval_envelopes", "quantizer_safety_composition", "adaptive_adverse_sources")),
                   numpy="numpy" in sys.modules, torch="torch" in sys.modules)
    assert not any(imports.values())
    oracle = dict(method="Literal integer source codes and full policy image sets; complete group-pair interpolation at baseDelta/4",
                  parent_source=binding["parent_source"], point_truth_sha256=sha256(point_bytes).hexdigest(),
                  point_records=5946, counts=counts, fibre_groups=len(groups), midpoint_queries=midpoint_queries,
                  actual_midpoint_outputs="Lossless output/header RLE references in fibres.json; exact residuals follow from stored sources/outputs.")
    (directory / "oracle.json").write_text(json.dumps(oracle, separators=(",", ":")) + "\n")
    audit = dict(status="passed", revision=report["revision"], counts=counts, point_records=5946,
                 fibre_groups=len(groups), midpoint_queries=midpoint_queries, forbidden_imports=imports,
                 corruptions_rejected=["joint-acceptance-mask", "decoded-point-output", "omitted-fibre-member", "even-midpoint-output"],
                 oracle_sha256=sha256((directory / "oracle.json").read_bytes()).hexdigest())
    (directory / "audit.json").write_text(json.dumps(audit, separators=(",", ":")) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
