"""Preserve complete cofinal reductions and ordered native witness queries."""

import argparse
import csv
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import subprocess
import zipfile

from cofinal_quantizer_sources import reduce_interval
from quantized_observation_fibres import encode
from word_interval_envelopes import SourceFormat, distance, power

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-13-word-interval-envelopes"
FILES = ("scripts/cofinal_quantizer_sources.py", "scripts/probe_cofinal_quantizer_sources.py",
         "scripts/audit_cofinal_quantizer_sources.py", "tests/test_cofinal_quantizer_sources.py",
         ".github/workflows/cofinal-quantizer-sources.yml", "scripts/word_interval_envelopes.py",
         "scripts/quantized_observation_fibres.py", "scripts/research_log_capsule.py")


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def integer(value):
    assert value.denominator == 1
    return value.numerator


def parent():
    manifest = json.loads((PARENT / "manifest.json").read_text())
    data = (PARENT / "evidence.zip").read_bytes()
    assert sha256(data).hexdigest() == manifest["capsule"]["sha256"] == "9c7eb0f517102e63c5e8b5527af45227928e0c9ada5bc49d6521fb45d337dc72"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    assert set(members) == set(manifest["capsule_members"])
    for name, metadata in manifest["capsule_members"].items():
        assert len(members[name]) == metadata["bytes"] and sha256(members[name]).hexdigest() == metadata["sha256"]
    return manifest, members


def signature(value, bound, tolerance, source):
    result = encode((value,), bound)
    level = None
    if abs(value) > tolerance:
        level = source.minimum - source.precision + 2
        while distance(value, power(level)) <= tolerance:
            level += 1
    return [result.header, level, integer(result.error / source.quantum)]


def dominates(left, right, critical):
    a, b = left[:2]
    c, d = right[:2]
    a = a if a is not None and a >= critical else None
    c = c if c is not None and c >= critical else None
    return (c is None or (a is not None and a >= c)) and (d is None or (b is not None and b <= d))


class Evidence:
    def __init__(self, formats):
        self.formats = formats
        self.types, self.signatures, self.queries = [], [], []
        self.type_lookup, self.query_lookup = {}, {}

    def get_type(self, name, bound, tolerance):
        domain = self.formats[name]
        source = SourceFormat(domain["precision"], domain["minimum"], domain["maximum"])
        key = name, bound, str(tolerance / source.quantum)
        if key not in self.type_lookup:
            self.type_lookup[key] = len(self.types)
            self.types.append(dict(format=name, q=bound, epsilon_units=key[2]))
            self.signatures.append([signature(unit * source.quantum, bound, tolerance, source) for unit in domain["units"]])
        return self.type_lookup[key]

    def reduction(self, name, lower, upper, bound, tolerance):
        domain = self.formats[name]
        source = SourceFormat(domain["precision"], domain["minimum"], domain["maximum"])
        result = reduce_interval(source, lower, upper, bound, tolerance)
        refs = []
        for query in result["queries"]:
            row = [name, integer(query.lower / source.quantum), integer(query.upper / source.quantum), query.exponent,
                   integer(query.point / source.quantum), integer(query.error / source.quantum)]
            key = tuple(row)
            if key not in self.query_lookup:
                self.query_lookup[key] = len(self.queries)
                self.queries.append(row)
            refs.append(self.query_lookup[key])
        type_id = self.get_type(name, bound, tolerance)
        representatives = []
        for row in result["representatives"]:
            index = domain["units"].index(integer(row["point"] / source.quantum))
            record = self.signatures[type_id][index]
            assert row["cover"] == record[0] and row["failure"] == record[1]
            representatives.append(index)
        return type_id, result, representatives, refs


def reductions(path, members, evidence):
    counts = dict(cases=0, source_occurrences=0, reductions=0, word_bindings=0,
                  poison=0, safe=0, zero=0, two_representatives=0, query_calls=0, search_comparisons=0)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("row", "type", "kind", "critical", "cover", "representatives", "mapping", "queries", "search_comparisons"))
        for ordinal, row in enumerate(csv.DictReader(io.StringIO(members["scalars.csv"].decode()))):
            name, bound = row["format"], int(row["q"])
            domain = evidence.formats[name]
            source = SourceFormat(domain["precision"], domain["minimum"], domain["maximum"])
            lo, hi = int(row["l0"]), int(row["u0"])
            lower, upper = domain["units"][lo] * source.quantum, domain["units"][hi] * source.quantum
            step = source.quantum if row["cover"] == "none" else power(int(row["cover"]))
            budgets = sorted({F(0), max(F(0), step / 4 - source.quantum), step / 4, step / 2, F(row["error"])})
            for tolerance in budgets:
                type_id, result, representatives, refs = evidence.reduction(name, lower, upper, bound, tolerance)
                assert all(lo <= i <= hi for i in representatives)
                points = evidence.signatures[type_id]
                mapping = []
                for index in range(lo, hi + 1):
                    if result["kind"] == "poison":
                        assert points[representatives[0]][2] * source.quantum > tolerance
                        target = 0
                    else:
                        assert max(point[2] * source.quantum for point in points[lo:hi + 1]) <= tolerance
                        target = next(j for j, candidate in enumerate(representatives)
                                      if dominates(points[candidate], points[index], result["critical"]))
                    mapping.append(str(target))
                writer.writerow((ordinal, type_id, result["kind"], result["critical"],
                                 "none" if result["cover"] is None else result["cover"],
                                 ";".join(map(str, representatives)), "".join(mapping), ";".join(map(str, refs)), result["search_comparisons"]))
                counts["reductions"] += 1
                counts["word_bindings"] += hi - lo + 1
                counts[result["kind"]] += 1
                counts["two_representatives"] += len(representatives) == 2
                counts["query_calls"] += len(refs)
                counts["search_comparisons"] += result["search_comparisons"]
            counts["cases"] += 1
            counts["source_occurrences"] += hi - lo + 1
    assert counts["cases"] == 9472 and counts["source_occurrences"] == 187840
    return counts


def controls(evidence):
    domain = SourceFormat(3, 0, 3)
    values = [F(i, 4) for i in range(4, 33) if domain.contains(F(i, 4))]
    def rows(points, source):
        return [dict(point=str(x), signature=signature(x, 7, F(1, 16), source)) for x in points]
    full = rows(values, domain)
    sparse_domain = SourceFormat(8, -126, 127)
    sparse = rows([F(7, 4), F(7, 2), F(7)], sparse_domain)
    rejected = []
    for args, kwargs in (((domain, 1, 8, 7, F(1, 16)), {}),
                         ((sparse_domain, F(7, 4), 7, 7, F(1, 16)), dict(relation="sparse"))):
        try:
            reduce_interval(*args, **kwargs)
        except ValueError:
            rejected.append(True)
        else:
            rejected.append(False)
    assert rejected == [True, True]
    type_id, result, representatives, refs = evidence.reduction("bf16", F(253, 4), F(255, 4), 127, F(3, 8))
    assert [evidence.formats["bf16"]["units"][i] * sparse_domain.quantum for i in representatives] == [F(127, 2), F(255, 4)]
    return dict(precision=dict(precision=3, minimum=0, maximum=3, q=7, tolerance="1/16", rows=full, rejected=rejected[0]),
                sparse=dict(precision=8, minimum=-126, maximum=127, q=7, tolerance="1/16", rows=sparse,
                            rejected=rejected[1], relation="sparse"),
                bf16=dict(type=type_id, representatives=representatives, queries=refs,
                          critical=result["critical"], search_comparisons=result["search_comparisons"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status="started", revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  python=platform.python_version(), sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  general_proofs_executed=False, global_optimization_solved=False, hardware_energy=False,
                  simulator_speedup=False, neural_quality=False)
    save(output / "report.json", report)
    try:
        manifest, members = parent()
        evidence = Evidence(json.loads(members["formats.json"]))
        counts = reductions(output / "reductions.csv", members, evidence)
        control = controls(evidence)
        binding = dict(parent_source=manifest["source_revision"], parent_run=manifest["run_id"], capsule=manifest["capsule"],
                       files={name: dict(path=str((PARENT / name).relative_to(ROOT)), bytes=(PARENT / name).stat().st_size,
                                        sha256=sha256((PARENT / name).read_bytes()).hexdigest()) for name in ("evidence.zip", "manifest.json")},
                       types=evidence.types, source_relation="full-word-interval",
                       schema="Signature types/points and queries are interned; ordered refs and every source replacement retained.")
        for name, value in (("inputs.json", binding), ("signatures.json", evidence.signatures),
                            ("queries.json", evidence.queries), ("controls.json", control)):
            save(output / name, value)
        report.update(status="passed", counts=counts, query_types=len(evidence.types), unique_peak_queries=len(evidence.queries),
                      point_signatures=sum(map(len, evidence.signatures)),
                      table_hashes={name: sha256((output / name).read_bytes()).hexdigest()
                                    for name in ("inputs.json", "signatures.json", "reductions.csv", "queries.json", "controls.json")})
    except Exception as error:
        report.update(status="failed", failure=repr(error))
        raise
    finally:
        save(output / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
