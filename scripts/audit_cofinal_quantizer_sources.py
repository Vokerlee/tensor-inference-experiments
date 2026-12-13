"""Literal integer-quantum audit, independent of all candidate quantizer code."""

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
PARENT = ROOT / "reports/statistics/2026-12-13-word-interval-envelopes"


def load(path):
    return json.loads(path.read_text())


def binary(k):
    return F(2) ** k


def delta_exponent(domain):
    return domain["minimum"] - domain["precision"] + 1


def admitted(u, domain):
    u = abs(u)
    limit = ((1 << domain["precision"]) - 1) << (domain["maximum"] - domain["minimum"])
    return type(u) is int and u <= limit and u % (1 << max(0, u.bit_length() - domain["precision"])) == 0


def words(left, right, domain):
    assert 0 <= left <= right and admitted(left, domain) and admitted(right, domain)
    point = left
    while point <= right:
        yield point
        point += 1 << max(0, point.bit_length() - domain["precision"])


def residual(u, k):
    if k <= 0:
        return 0
    step = 1 << k
    quotient, residue = divmod(abs(u), step)
    quotient += residue * 2 > step or (residue * 2 == step and quotient % 2 == 1)
    return abs(abs(u) - quotient * step)


def cover(u, q, domain):
    u = abs(u)
    if not u:
        return None
    k = u.bit_length() - q.bit_length()
    while F(u) > q * binary(k):
        k += 1
    return delta_exponent(domain) + k


def signature(u, q, eps, domain):
    c = cover(u, q, domain)
    b = None
    if abs(u) > eps:
        k = 1
        while residual(u, k) <= eps:
            k += 1
        b = delta_exponent(domain) + k
    error = 0 if c is None else residual(u, c - delta_exponent(domain))
    return [c, b, error]


def critical(eps, domain):
    k = 1
    while binary(k - 1) <= eps:
        k += 1
    return delta_exponent(domain) + k


def dominates(left, right, level):
    a, b = left[:2]
    c, d = right[:2]
    a = a if a is not None and a >= level else None
    c = c if c is not None and c >= level else None
    return (c is None or (a is not None and a >= c)) and (d is None or (b is not None and b <= d))


def parent(binding):
    assert binding["source_relation"] == "full-word-interval"
    manifest = load(PARENT / "manifest.json")
    assert binding["parent_source"] == manifest["source_revision"] == "40139979d5777003b2e24fc39d0110266fa2c53a"
    assert binding["parent_run"] == manifest["run_id"] == 49087325805
    assert binding["capsule"] == manifest["capsule"]
    for name in ("evidence.zip", "manifest.json"):
        path = PARENT / name
        assert binding["files"][name] == dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                                            sha256=sha256(path.read_bytes()).hexdigest())
    data = (PARENT / "evidence.zip").read_bytes()
    assert sha256(data).hexdigest() == "9c7eb0f517102e63c5e8b5527af45227928e0c9ada5bc49d6521fb45d337dc72"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    assert set(members) == set(manifest["capsule_members"])
    for name, metadata in manifest["capsule_members"].items():
        assert metadata == dict(bytes=len(members[name]), sha256=sha256(members[name]).hexdigest())
    return json.loads(members["formats.json"]), list(csv.DictReader(io.StringIO(members["scalars.csv"].decode())))


class Oracle:
    def __init__(self, domains, queries):
        self.domains, self.queries = domains, queries
        self.literal_words = 0

    def peak(self, row):
        name, left, right, k, point, error = row
        domain = self.domains[name]
        assert admitted(point, domain) and left <= point <= right
        values = list(words(left, right, domain))
        expected = max(residual(u, k - delta_exponent(domain)) for u in values)
        assert error == expected == residual(point, k - delta_exponent(domain))
        self.literal_words += len(values)

    def trace(self, row, name, lo, hi, q, eps):
        domain = self.domains[name]
        unit = delta_exponent(domain)
        level = critical(eps, domain)
        low = 0 if lo <= 0 <= hi else min(abs(lo), abs(hi))
        high = max(abs(lo), abs(hi))
        c = cover(high, q, domain)
        refs = [] if not row["queries"] else list(map(int, row["queries"].split(";")))
        cursor = comparisons = 0

        def query(left, right, k):
            nonlocal cursor
            assert cursor < len(refs)
            actual = self.queries[refs[cursor]]
            cursor += 1
            assert actual[:4] == [name, left, right, k]
            return actual[4], actual[5]

        def first(left, right):
            nonlocal comparisons
            if right <= eps:
                return left
            a, z = level, cover(2 * right, 1, domain)
            span = z - a + 1
            count = 0
            assert span >= 1
            while a < z:
                middle = (a + z) // 2
                _, error = query(left, right, middle)
                if error > eps:
                    z = middle
                else:
                    a = middle + 1
                count += 1
            assert count <= (span - 1).bit_length()
            comparisons += count
            point, error = query(left, right, a)
            assert error > eps and signature(point, q, eps, domain)[1] == a
            return point

        poison = None
        if high and c > unit:
            boundary = q * binary(c - unit - 1)
            # Enumerated native successor, independently of candidate rounding.
            tail = [u for u in words(low, high, domain) if u > boundary]
            assert tail
            point, error = query(tail[0], high, c)
            if error > eps:
                poison = point
        if not high:
            kind, selected = "zero", [0]
        elif poison is not None:
            kind, selected = "poison", [first(poison, poison)]
        else:
            kind, parts = "safe", [(low, high)]
            if c > level:
                assert all(cover(u, q, domain) == c for u in words(low, high, domain))
            if c == level:
                boundary = q * binary(level - unit - 1)
                below = [u for u in words(low, high, domain) if u <= boundary]
                above = [u for u in words(low, high, domain) if u > boundary]
                parts = [(part[0], part[-1]) for part in (below, above) if part]
            selected = [first(a, b) for a, b in parts]
        selected = [u if lo <= u <= hi else -u for u in selected]
        assert row["kind"] == kind and int(row["critical"]) == level
        assert row["cover"] == ("none" if c is None else str(c))
        assert int(row["search_comparisons"]) == comparisons and cursor == len(refs)
        representatives = list(map(int, row["representatives"].split(";")))
        assert [domain["units"][i] for i in representatives] == selected
        return len(refs), comparisons


def check_mapping(row, domain, points, lo, hi, eps):
    representatives = list(map(int, row["representatives"].split(";")))
    assert 1 <= len(representatives) <= 2 and all(lo <= i <= hi for i in representatives)
    mapping = row["mapping"]
    assert len(mapping) == hi - lo + 1
    if row["kind"] == "poison":
        assert len(representatives) == 1 and points[representatives[0]][2] > eps
    else:
        assert all(points[i][2] <= eps for i in range(lo, hi + 1))
    for i, replacement in zip(range(lo, hi + 1), mapping):
        assert replacement in ("0", "1") and int(replacement) < len(representatives)
        if row["kind"] != "poison":
            assert dominates(points[representatives[int(replacement)]], points[i], int(row["critical"]))


def check_controls(control, domains, binding, signatures, oracle):
    for name, p, expected in (("precision", 3, None), ("sparse", 8, [F(7, 4), F(7, 2), F(7)])):
        record = control[name]
        assert record["precision"] == p and record["q"] == 7 and record["tolerance"] == "1/16" and record["rejected"] is True
        domain = dict(precision=p, minimum=record["minimum"], maximum=record["maximum"])
        quantum = binary(delta_exponent(domain))
        eps = F(1, 16) / quantum
        if expected is None:
            expected = [u * quantum for u in words(int(1 / quantum), int(8 / quantum), domain)]
        else:
            assert record["relation"] == "sparse"
        assert [F(r["point"]) for r in record["rows"]] == expected
        sigs = [signature(int(x / quantum), 7, eps, domain) for x in expected]
        assert [r["signature"] for r in record["rows"]] == sigs
        level = critical(eps, domain)
        classes = set(tuple(s[:2]) for s in sigs)
        frontier = [s for s in classes if not any(t != s and dominates(t, s, level) for t in classes)]
        assert len(frontier) >= 3
    row = control["bf16"]
    query_type = binding["types"][row["type"]]
    assert query_type["format"] == "bf16" and query_type["q"] == 127
    domain = domains["bf16"]
    quantum = binary(delta_exponent(domain))
    assert F(query_type["epsilon_units"]) * quantum == F(3, 8)
    expected = [F(127, 2), F(255, 4)]
    assert [domain["units"][i] * quantum for i in row["representatives"]] == expected
    temporary = dict(kind="safe", critical=row["critical"], cover="0", representatives=";".join(map(str, row["representatives"])),
                     queries=";".join(map(str, row["queries"])), search_comparisons=row["search_comparisons"])
    oracle.trace(temporary, "bf16", int(F(253, 4) / quantum), int(F(255, 4) / quantum), 127, F(3, 8) / quantum)
    assert [signatures[row["type"]][i][1] for i in row["representatives"]] == [0, 7]


def reject(function):
    try:
        function()
    except (AssertionError, ValueError, IndexError, KeyError):
        return
    raise AssertionError("Corrupt evidence accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report, binding = load(directory / "report.json"), load(directory / "inputs.json")
    assert report["status"] == "passed" and report["revision"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert len(report["sources"]) == 8
    for name, digest in report["sources"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    for name, digest in report["table_hashes"].items():
        assert sha256((directory / name).read_bytes()).hexdigest() == digest
    assert all(report[k] is False for k in ("general_proofs_executed", "global_optimization_solved", "hardware_energy", "simulator_speedup", "neural_quality"))
    domains, old_rows = parent(binding)
    signatures, queries = load(directory / "signatures.json"), load(directory / "queries.json")
    assert len(signatures) == len(binding["types"]) == report["query_types"]
    assert len(queries) == report["unique_peak_queries"] and len({tuple(q) for q in queries}) == len(queries)
    for specification, actual in zip(binding["types"], signatures):
        domain = domains[specification["format"]]
        expected = [signature(u, specification["q"], F(specification["epsilon_units"]), domain) for u in domain["units"]]
        assert actual == expected
    assert sum(map(len, signatures)) == report["point_signatures"]
    oracle = Oracle(domains, queries)
    for row in queries:
        oracle.peak(row)
    with (directory / "reductions.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    counts = dict(cases=0, source_occurrences=0, reductions=0, word_bindings=0, poison=0, safe=0, zero=0,
                  two_representatives=0, query_calls=0, search_comparisons=0)
    cursor, used_types, used_queries = 0, set(), set()
    sample = None
    for ordinal, old in enumerate(old_rows):
        name, q = old["format"], int(old["q"])
        domain = domains[name]
        lo, hi = int(old["l0"]), int(old["u0"])
        quantum = binary(delta_exponent(domain))
        s = F(1) if old["cover"] == "none" else binary(int(old["cover"])) / quantum
        budgets = sorted({F(0), max(F(0), s / 4 - 1), s / 4, s / 2, F(old["error"]) / quantum})
        for eps in budgets:
            row = rows[cursor]
            cursor += 1
            type_id = int(row["type"])
            assert int(row["row"]) == ordinal and binding["types"][type_id] == dict(format=name, q=q, epsilon_units=str(eps))
            check_mapping(row, domain, signatures[type_id], lo, hi, eps)
            calls, comparisons = oracle.trace(row, name, domain["units"][lo], domain["units"][hi], q, eps)
            counts["reductions"] += 1
            counts["word_bindings"] += hi - lo + 1
            counts[row["kind"]] += 1
            counts["two_representatives"] += ";" in row["representatives"]
            counts["query_calls"] += calls
            counts["search_comparisons"] += comparisons
            used_types.add(type_id)
            used_queries.update(map(int, row["queries"].split(";")) if row["queries"] else [])
            if sample is None and ";" in row["representatives"]:
                sample = row, domain, signatures[type_id], lo, hi, eps
        counts["cases"] += 1
        counts["source_occurrences"] += hi - lo + 1
    assert cursor == len(rows) and counts == report["counts"]
    assert counts["cases"] == 9472 and counts["source_occurrences"] == 187840
    control = load(directory / "controls.json")
    check_controls(control, domains, binding, signatures, oracle)
    used_types.add(control["bf16"]["type"])
    used_queries.update(control["bf16"]["queries"])
    assert used_types == set(range(len(signatures))) and used_queries == set(range(len(queries)))
    row, domain, points, lo, hi, eps = sample
    bad = dict(row, representatives=row["representatives"].split(";")[0])
    reject(lambda: check_mapping(bad, domain, points, lo, hi, eps))
    damaged = copy.deepcopy(control)
    damaged["precision"]["rows"][0]["signature"][1] = -999
    reject(lambda: check_controls(damaged, domains, binding, signatures, oracle))
    peak = next(q for q in queries if q[5] > 0)
    damaged_peak = list(peak)
    damaged_peak[5] += 1
    reject(lambda: oracle.peak(damaged_peak))
    reject(lambda: parent(dict(binding, source_relation="sparse")))
    imports = dict(candidate="cofinal_quantizer_sources" in sys.modules, producer="probe_cofinal_quantizer_sources" in sys.modules,
                   old_helpers=any(n in sys.modules for n in ("word_interval_envelopes", "quantized_observation_fibres")),
                   numpy="numpy" in sys.modules, torch="torch" in sys.modules)
    assert not any(imports.values())
    result = dict(method="Literal native-word traversal and integer quotient/residue/parity; complete ordered acquisition replay",
                  counts=counts, literal_peak_word_visits=oracle.literal_words, query_types=len(signatures),
                  unique_peak_queries=len(queries), point_signatures=report["point_signatures"], general_proofs_executed=False)
    (directory / "oracle.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    audit = dict(status="passed", revision=report["revision"], counts=counts, forbidden_imports=imports,
                 corruptions_rejected=["removed-witness", "first-failure-level", "unattained-peak", "source-relation"],
                 oracle_sha256=sha256((directory / "oracle.json").read_bytes()).hexdigest())
    (directory / "audit.json").write_text(json.dumps(audit, separators=(",", ":")) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
