"""Independent integer-word replay of phase predictions and frozen oldrow checks.

Old scalar extrema are immutable certified inputs. No old producer or numerical
helper is imported, and no universal theorem is proved by this finite audit.
"""

import argparse
import copy
import csv
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "cofinal": ("2026-12-13-cofinal-quantizer-sources", "8b52fb5825af4a208792bb1a2cee270605e1c0e9", 49098166975,
                "8cbac5b88ef5c1a97f57afe109ba954e5d69477ab65be8a8f43bb51fc21c1f5e"),
    "word": ("2026-12-13-word-interval-envelopes", "40139979d5777003b2e24fc39d0110266fa2c53a", 49087325805,
             "9c7eb0f517102e63c5e8b5527af45227928e0c9ada5bc49d6521fb45d337dc72"),
}


def load(path):
    return json.loads(path.read_text())


def binary(exponent):
    return F(2) ** exponent


def unit_exponent(domain):
    return domain["minimum"] - domain["precision"] + 1


def largest(domain):
    return ((1 << domain["precision"]) - 1) << (domain["maximum"] - domain["minimum"])


def admitted(u, domain):
    return type(u) is int and abs(u) <= largest(domain) and abs(u) % (1 << max(0, abs(u).bit_length() - domain["precision"])) == 0


def rank(u, domain):
    assert u >= 0 and admitted(u, domain)
    normal = 1 << (domain["precision"] - 1)
    if u < normal:
        return u
    shifts = u.bit_length() - domain["precision"]
    mantissa = u // (1 << shifts)
    return (shifts + 1) * normal + mantissa - normal


def encode(values, domain, q, eps):
    assert values and all(admitted(value, domain) for value in values)
    maximum = max(map(abs, values))
    k = None
    if maximum:
        k = maximum.bit_length() - q.bit_length()
        while F(maximum) > q * binary(k):
            k += 1
    step = binary(k) if k is not None else F(1)
    codes = []
    for value in values:
        ratio = abs(F(value)) / step
        quotient, residue = divmod(ratio.numerator, ratio.denominator)
        quotient += residue * 2 > ratio.denominator or (residue * 2 == ratio.denominator and quotient % 2 == 1)
        codes.append(-quotient if value < 0 else quotient)
    decoded = [code * step for code in codes]
    error = max(abs(F(value) - decoded_value) for value, decoded_value in zip(values, decoded))
    assert all(abs(code) <= q for code in codes)
    return dict(values=list(values), header=None if k is None else k + unit_exponent(domain), codes=codes,
                decoded=list(map(str, decoded)), error=str(error), failure=error > eps)


def phase(specification, domain):
    q, eps = specification["q"], F(specification["epsilon_units"])
    assert type(q) is int and q >= 1 and q % 2 == 1 and domain["precision"] >= q.bit_length() + 1 and eps >= 0
    k = 1
    while (1 << (k - 1)) <= eps:
        k += 1
    step, threshold = 1 << k, q * (1 << (k - 1))
    gap = successor = None
    exceptional = False
    if threshold <= largest(domain):
        assert admitted(threshold, domain)
        successor = threshold + (1 << max(0, threshold.bit_length() - domain["precision"]))
        assert admitted(successor, domain) and rank(successor, domain) == rank(threshold, domain) + 1
        gap = successor - threshold
        # Determine the flag from an actual scalar encoding, not the gap formula.
        encoded = encode((successor,), domain, q, eps)
        assert encoded["header"] == unit_exponent(domain) + k
        exceptional = not encoded["failure"]
    highest = encode((largest(domain),), domain, q, eps)["header"]
    return dict(critical=unit_exponent(domain) + k, step_units=str(step), threshold_units=str(threshold),
                gap_units=None if gap is None else str(gap), successor_units=None if successor is None else str(successor),
                exceptional=exceptional, source_maximum=largest(domain), highest_cover=highest)


def program(index, record, domain, lower, upper, trigger, anchor, points, kind, complete, relation="full-word-interval"):
    q, eps = record["q"], F(record["epsilon_units"])
    rows = []
    for value in points:
        scalar = encode((value,), domain, q, eps)
        a = encode((trigger, value), domain, q, eps)
        b = encode((value, anchor), domain, q, eps)
        rows.append(dict(z=value, scalar=scalar, a=a, b=b, fallbacks=int(a["failure"]) + int(b["failure"])))
    return dict(kind=kind, type=index, lower=lower, upper=upper, trigger=trigger, anchor=anchor,
                positive_word_ranks=[rank(value, domain) for value in points],
                native_word_count=rank(upper, domain) - rank(lower, domain) + 1 if relation == "full-word-interval" else len(points),
                point_set_complete=complete, source_relation=relation, rows=rows,
                maximum_fallbacks=max(row["fallbacks"] for row in rows))


def catalogue(specifications, domains):
    types, witnesses = [], []
    for index, specification in enumerate(specifications):
        domain = domains[specification["format"]]
        expected = phase(specification, domain)
        record = dict(specification, source_relation="full-word-interval", phase=expected)
        types.append(record)
        threshold, maximum = int(expected["threshold_units"]), expected["source_maximum"]
        if expected["successor_units"] is not None:
            successor = int(expected["successor_units"])
            witness = program(index, record, domain, threshold, successor, int(expected["step_units"]) // 2, successor,
                              (threshold, successor), "boundary", True)
            expected_flags = [(False, True), (True, False)] if expected["exceptional"] else [(False, True), (True, True)]
            assert [(r["a"]["failure"], r["b"]["failure"]) for r in witness["rows"]] == expected_flags
        else:
            witness = program(index, record, domain, 0, maximum, 0, maximum, (0, maximum), "all-safe", False)
            halfstep = binary(expected["highest_cover"] - unit_exponent(domain) - 1)
            witness["highest_halfstep_units"] = str(halfstep)
            assert halfstep <= F(specification["epsilon_units"]) and witness["maximum_fallbacks"] == 0
        witnesses.append(witness)
    return types, witnesses


def parent_inputs(binding):
    assert binding["source_relation"] == "full-word-interval"
    assert (binding["original_types"], binding["original_reductions"], binding["parent_scalar_cases"]) == (184, 38808, 9472)
    result = {}
    for key, (slug, revision, run, digest) in PARENTS.items():
        folder = ROOT / "reports/statistics" / slug
        manifest = load(folder / "manifest.json")
        record = binding["parents"][key]
        assert record["source"] == manifest["source_revision"] == revision
        assert record["run"] == manifest["run_id"] == run and record["capsule"] == manifest["capsule"]
        for name in ("evidence.zip", "manifest.json"):
            data = (folder / name).read_bytes()
            assert record["files"][name] == dict(path=str((folder / name).relative_to(ROOT)), bytes=len(data), sha256=sha256(data).hexdigest())
        data = (folder / "evidence.zip").read_bytes()
        assert sha256(data).hexdigest() == digest
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        assert set(members) == set(manifest["capsule_members"])
        for name, metadata in manifest["capsule_members"].items():
            assert metadata == dict(bytes=len(members[name]), sha256=sha256(members[name]).hexdigest())
        result[key] = members
    return result


def specifications(original, domains):
    result = list(original)
    lookup = {(r["format"], r["q"], r["epsilon_units"]): i for i, r in enumerate(result)}
    assert len(result) == len(lookup) == 184
    edge = F(1, 2) - binary(-18)
    fixed = (("bf16-boundary", "bf16", F(3, 8)), ("fp32-matched", "binary32", F(3, 8)),
             ("fp32-left-edge", "binary32", edge), ("fp32-below-edge", "binary32", edge - binary(-149)),
             ("fp32-halfstep", "binary32", F(1, 2)), ("bf16-gradual", "bf16", F(0)),
             ("fp32-gradual", "binary32", F(0)), ("bf16-top", "bf16", binary(120)),
             ("bf16-all-safe", "bf16", binary(121)))
    controls = []
    for name, fmt, epsilon in fixed:
        units = str(epsilon / binary(unit_exponent(domains[fmt])))
        key = fmt, 127, units
        if key not in lookup:
            lookup[key] = len(result)
            result.append(dict(format=fmt, q=127, epsilon_units=units))
        controls.append(dict(name=name, type=lookup[key], witness=lookup[key]))
    return result, controls


def check_row(row, ordinal, old, scalar, types, domains):
    index = int(old["type"])
    record = types[index]
    assert scalar["format"] == record["format"] and int(scalar["q"]) == record["q"]
    tolerance = F(record["epsilon_units"]) * binary(unit_exponent(domains[record["format"]]))
    native, real = F(scalar["error"]) > tolerance, F(scalar["real"]) > tolerance
    chi = record["phase"]["exceptional"]
    representatives = len(old["representatives"].split(";"))
    assert row == dict(ordinal=str(ordinal), parentrow=old["row"], type=str(index), chi=str(int(chi)),
                       representatives=str(representatives), native_possible=str(int(native)), real_possible=str(int(real)))
    if not chi:
        assert representatives == 1 and native == real
    return chi, representatives == 2, native != real


def reject(function):
    try:
        function()
    except (AssertionError, ValueError, KeyError, IndexError):
        return
    raise AssertionError("Corrupt evidence accepted")


def require(value):
    assert value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report, inputs = load(directory / "report.json"), load(directory / "inputs.json")
    assert report["status"] == "passed" and report["revision"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert len(report["sources"]) == 8
    for name, digest in report["sources"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    for name, digest in report["table_hashes"].items():
        assert sha256((directory / name).read_bytes()).hexdigest() == digest
    assert all(report[k] is False for k in ("general_proofs_executed", "old_producers_replayed", "hardware_energy", "simulator_speedup", "neural_quality"))
    parents = parent_inputs(inputs)
    domains = json.loads(parents["word"]["formats.json"])
    original = json.loads(parents["cofinal"]["inputs.json"])["types"]
    expected_specs, expected_controls = specifications(original, domains)
    expected_types, expected_witnesses = catalogue(expected_specs, domains)
    actual_types, actual_witnesses = load(directory / "types.json"), load(directory / "witnesses.json")
    assert actual_types == expected_types
    index = expected_controls[1]["type"]
    record, domain = expected_types[index], domains["binary32"]
    quantum = binary(unit_exponent(domain))
    lower, upper = int(F(127, 2) / quantum), int(F(255, 4) / quantum)
    trigger, successor = int(F(1, 2) / quantum), int(expected_types[index]["phase"]["successor_units"])
    matched = program(index, record, domain, lower, upper, trigger, upper, (lower, successor, upper), "matched-full", False)
    assert matched["native_word_count"] == 65537 and matched["rows"][1]["fallbacks"] == 2
    expected_controls[1]["witness"] = len(expected_witnesses)
    expected_witnesses.append(matched)
    sparse = program(index, record, domain, lower, upper, trigger, upper, (lower, upper), "sparse-container", True, "sparse")
    assert sparse["maximum_fallbacks"] == 1
    expected_controls.append(dict(name="semantic-support", type=index, witness=len(expected_witnesses), rejected=True))
    expected_witnesses.append(sparse)
    assert actual_witnesses == expected_witnesses and load(directory / "controls.json") == expected_controls
    assert report["witness_programmes"] == len(expected_witnesses)
    old_rows = list(csv.DictReader(io.StringIO(parents["cofinal"]["reductions.csv"].decode())))
    scalars = list(csv.DictReader(io.StringIO(parents["word"]["scalars.csv"].decode())))
    with (directory / "checks.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(old_rows) == 38808 and len(scalars) == 9472
    counts = dict(original_types=184, catalogue_types=len(expected_types), reductions=len(rows), exceptional=0,
                  nonexceptional=0, two_representatives=0, native_real_disagreements=0, controls=len(expected_controls))
    for ordinal, (row, old) in enumerate(zip(rows, old_rows, strict=True)):
        chi, two, disagreement = check_row(row, ordinal, old, scalars[int(old["row"])], expected_types, domains)
        counts["exceptional" if chi else "nonexceptional"] += 1
        counts["two_representatives"] += two
        counts["native_real_disagreements"] += disagreement
    assert counts == report["counts"] and counts["two_representatives"] == 5138
    bad = copy.deepcopy(actual_types[0])
    bad["phase"]["exceptional"] = not bad["phase"]["exceptional"]
    reject(lambda: require(bad == expected_types[0]))
    target = next(i for i, row in enumerate(actual_types) if row["phase"]["successor_units"] is not None)
    bad = copy.deepcopy(actual_types[target])
    bad["phase"]["successor_units"] = str(int(bad["phase"]["successor_units"]) + 1)
    reject(lambda: require(bad == expected_types[target]))
    damaged = dict(inputs)
    del damaged["source_relation"]
    reject(lambda: parent_inputs(damaged))
    reject(lambda: require(len(rows[:-1]) == len(old_rows)))
    imports = dict(candidate="source_gap_phase" in sys.modules, producer="probe_source_gap_phase" in sys.modules,
                   old_helpers=any(n in sys.modules for n in ("cofinal_quantizer_sources", "word_interval_envelopes")),
                   numpy="numpy" in sys.modules, torch="torch" in sys.modules)
    assert not any(imports.values())
    oracle = dict(method="Integer source words and explicit RNE; flags determined by scalar successor encodings; all oldrow references checked",
                  counts=counts, witness_programmes=len(expected_witnesses), old_scalar_extrema_recomputed=False,
                  general_proofs_executed=False)
    (directory / "oracle.json").write_text(json.dumps(oracle, separators=(",", ":")) + "\n")
    audit = dict(status="passed", revision=report["revision"], counts=counts, forbidden_imports=imports,
                 corruptions_rejected=["phase-flag", "native-successor", "source-relation", "omitted-reduction"],
                 oracle_sha256=sha256((directory / "oracle.json").read_bytes()).hexdigest())
    (directory / "audit.json").write_text(json.dumps(audit, separators=(",", ":")) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
