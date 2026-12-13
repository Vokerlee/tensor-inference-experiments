"""Independent integer-quantum replay of the frozen native interval domains.

No candidate, producer, old quantizer helper or numerical package is imported.
Expected box errors come from literal point encodings, not anchor formulas.
"""

import argparse
import copy
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import product, zip_longest
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SMALL = (("toy2", 2, -1, 1, [1]), ("toy3", 3, -1, 1, [1, 3]),
         ("toy4", 4, -1, 1, [1, 3, 5, 7]), ("toy3single", 3, 0, 0, [1, 3]))
TRIPLES = (("q127_pos", "half", "H"), ("q7_pos", "half", "H"),
           ("sub_both", "normal_pos", "top_pos"), ("zero", "zero", "zero"),
           ("q127_pos", "q127_neg", "zero"), ("q7_pos", "q7_pos", "q7_pos"))


def binary(exponent):
    return F(2) ** exponent


def read(path):
    return json.loads(path.read_text())


def expected_domains():
    domains = {}
    for name, p, low, high, queries in SMALL:
        maximum = ((1 << p) - 1) << (high - low)
        units = [u for u in range(-maximum, maximum + 1)
                 if abs(u) % (1 << max(0, abs(u).bit_length() - p)) == 0]
        domains[name] = dict(precision=p, minimum=low, maximum=high, queries=queries,
                             units=units, fixtures=None, ranks=None)
    for name, p in (("bf16", 8), ("binary32", 24)):
        width = p - 1
        first_normal, last = 1 << width, (255 << width) - 1
        seven = 0x4060 if p == 8 else 0x40600000
        one27 = 0x427e if p == 8 else 0x427e0000
        half = 0x3f00 if p == 8 else 0x3f000000
        sixtyfour = 0x4280 if p == 8 else 0x42800000
        limits = dict(zero=[0, 0], sub_pos=[0, 3], sub_neg=[-3, 0], sub_both=[-3, 3],
                      normal_pos=[first_normal - 1, first_normal + 1],
                      normal_neg=[-first_normal - 1, -first_normal + 1],
                      top_pos=[last - 2, last], top_neg=[-last, -last + 2],
                      q7_pos=[seven - 1, seven + 1], q7_neg=[-seven - 1, -seven + 1],
                      q127_pos=[one27 - 1, one27 + 1], q127_neg=[-one27 - 1, -one27 + 1],
                      half=[half, half], H=[sixtyfour, sixtyfour])
        ranks = sorted(set(rank for lo, hi in limits.values() for rank in range(lo, hi + 1)))
        units = []
        for rank in ranks:
            exponent = abs(rank) >> width
            mantissa = abs(rank) & ((1 << width) - 1)
            integer = mantissa if exponent == 0 else (mantissa | (1 << width)) * (2 ** (exponent - 1))
            units.append(-integer if rank < 0 else integer)
        domains[name] = dict(precision=p, minimum=-126, maximum=127, queries=[7, 127],
                             units=units, ranks=ranks,
                             fixtures={key: [ranks.index(lo), ranks.index(hi)] for key, (lo, hi) in limits.items()})
    return domains


def literal(values, bound, domain):
    """Encode signed integer multiples of the source's minimum subnormal."""
    maximum = max(map(abs, values))
    if maximum == 0:
        return None, 0
    k = maximum.bit_length() - bound.bit_length()
    exceeds = maximum > (bound << k) if k >= 0 else (maximum << -k) > bound
    k += exceeds
    error = 0
    if k >= 0:
        step = 1 << k
        for value in values:
            quotient, residue = divmod(abs(value), step)
            if residue * 2 > step or (residue * 2 == step and quotient % 2):
                quotient += 1
            error = max(error, abs(abs(value) - quotient * step))
    return domain["minimum"] - domain["precision"] + 1 + k, error


class Oracle:
    def __init__(self, domains):
        self.domains = domains
        self.cache = {}

    def point(self, name, bound, indices):
        key = (name, bound, tuple(indices))
        if key not in self.cache:
            domain = self.domains[name]
            self.cache[key] = literal(tuple(domain["units"][i] for i in indices), bound, domain)
        return self.cache[key]

    def maximum(self, name, bound, box):
        return max(self.point(name, bound, indices)[1]
                   for indices in product(*(range(lo, hi + 1) for lo, hi in box)))


def choices(domain):
    if domain["fixtures"] is not None:
        return list(domain["fixtures"].values())
    return [[lo, hi] for lo in range(len(domain["units"])) for hi in range(lo, len(domain["units"]))]


def quantum(domain):
    return binary(domain["minimum"] - domain["precision"] + 1)


def grid_distance(value, step):
    ratio = F(value) / step
    floor = ratio.numerator // ratio.denominator
    return min(ratio - floor, floor + 1 - ratio) * step


def real_upper(units, box, cover, delta):
    if cover is None:
        return F(0)
    step = binary(cover) / delta
    worst = F(0)
    for lo, hi in box:
        left, right = units[lo], units[hi]
        rational = F(left) / step - F(1, 2)
        integer = rational.numerator // rational.denominator
        integer += rational.denominator != 1
        first_peak = (integer + F(1, 2)) * step
        local = step / 2 if first_peak <= right else max(grid_distance(left, step), grid_distance(right, step))
        worst = max(worst, local)
    return worst * delta


def check_row(row, name, bound, box, oracle):
    domain = oracle.domains[name]
    delta, units = quantum(domain), domain["units"]
    assert row["format"] == name and int(row["q"]) == bound
    for i, (lo, hi) in enumerate(box):
        assert [int(row[f"l{i}"]), int(row[f"u{i}"])] == [lo, hi]
    magnitudes = [max(abs(units[lo]), abs(units[hi])) for lo, hi in box]
    cover, _ = literal(magnitudes, bound, domain)
    assert row["cover"] == ("none" if cover is None else str(cover))
    expected = oracle.maximum(name, bound, box) * delta
    assert F(row["error"]) == expected and F(row["literal"]) == expected
    real = real_upper(units, box, cover, delta)
    assert F(row["real"]) == real and real >= expected
    anchors = 0 if cover is None else sum(m * delta > bound * binary(cover) / 2 for m in magnitudes)
    assert row["anchor"] == ("zero" if not anchors else "unique" if anchors == 1 else "multiple")
    midpoints, residuals, reads = (int(row[key]) for key in ("midpoints", "residuals", "reads"))
    dimension = len(box)
    assert 0 <= midpoints <= dimension + 1 and 0 <= residuals <= 2 * midpoints
    assert residuals % 2 == 0
    fine = cover is None or binary(cover) <= delta
    assert reads == dimension * (1 if fine else 2)
    if fine:
        assert expected == 0 and midpoints == residuals == 0
    return expected < real


def audit_table(rows, domains, dimension, oracle):
    expected = []
    occurrences = 0
    for name, domain in domains.items():
        if dimension == 2 and name not in ("toy2", "toy3single", "bf16", "binary32"):
            continue
        for bound in domain["queries"]:
            for box in product(choices(domain), repeat=dimension):
                expected.append((name, bound, box))
    gaps = 0
    for row, specification in zip_longest(rows, expected):
        assert row is not None and specification is not None, "Missing/extra box case"
        name, bound, box = specification
        gaps += check_row(row, name, bound, box, oracle)
        size = 1
        for lo, hi in box:
            size *= hi - lo + 1
        occurrences += size
    return dict(cases=len(expected), source_occurrences=occurrences, strict_real_hull_gaps=gaps)


def check_controls(control):
    assert control["rejected"] == ["precision", "even", "locked", "unverified", "sparse"]
    assert control["alias"]["relation"] == "locked"
    bf = dict(precision=8, minimum=-126, maximum=127)
    def error(values, bound, domain):
        delta = quantum(domain)
        unit_values = [F(value) / delta for value in values]
        assert all(value.denominator == 1 for value in unit_values)
        return literal([int(value) for value in unit_values], bound, domain)[1] * delta
    j = list(map(F, control["alias"]["values"]))
    assert j == [F(253, 4), F(127, 2), F(255, 4)]
    assert max(error([z, z], 127, bf) for z in j) == F(control["alias"]["locked"]) == F(1, 4)
    assert max(error(values, 127, bf) for values in product(j, repeat=2)) == F(control["alias"]["independent"]) == F(1, 2)
    precision = control["precision"]
    assert list(map(F, precision["values"])) == [F(7, 4), F(2), F(5, 2), F(3)]
    assert max(error([value], 5, dict(precision=3, minimum=-1, maximum=1))
               for value in precision["values"]) == F(precision["actual"]) == F(1, 4)
    psource = dict(precision=3, minimum=-1, maximum=1)
    punits = [int(F(value) / quantum(psource)) for value in precision["values"]]
    pcover = literal([max(punits)], 5, psource)[0]
    assert max(literal([u], 5, psource)[1] for u in punits
               if literal([u], 5, psource)[0] == pcover) * quantum(psource) == F(precision["coarse"]) == 0
    assert control["peak"] == dict(values=["2", "3"], step="1", actual="0", real="1/2")
    assert all(grid_distance(F(x), F(1)) == 0 for x in control["peak"]["values"])
    even = control["even"]
    source = dict(precision=5, minimum=-1, maximum=1)
    delta = quantum(source)
    candidates = [u for u in range(int(F(3, 2) / delta), int(F(17, 8) / delta) + 1)
                  if u % (1 << max(0, u.bit_length() - 5)) == 0]
    assert max(literal([u], 2, source)[1] for u in candidates) * delta == F(even["actual"]) == F(1, 2)
    assert even["q"] == 2 and F(even["lower"]) == F(3, 2) and F(even["upper"]) == F(17, 8)
    ecover = literal([max(candidates)], 2, source)[0]
    assert max(literal([u], 2, source)[1] for u in candidates
               if literal([u], 2, source)[0] == ecover) * delta == F(even["coarse"]) == F(1, 8)
    assert list(map(F, control["sparse"]["values"])) == [F(253, 4), F(64)]
    assert max(error([x], 127, bf) for x in control["sparse"]["values"]) == F(control["sparse"]["actual"]) == F(1, 4)
    sunits = [int(F(x) / quantum(bf)) for x in control["sparse"]["values"]]
    scover = literal([max(sunits)], 127, bf)[0]
    assert max(literal([u], 127, bf)[1] for u in sunits
               if literal([u], 127, bf)[0] == scover) * quantum(bf) == F(control["sparse"]["coarse"]) == 0
    assert control["trim"] == dict(lower="509/4", upper="511/4", admitted=["255/2", "255/2"])
    assert 127 < F(control["trim"]["lower"]) < F(255, 2) < F(control["trim"]["upper"]) < 128
    word_values = [((128 + (word & 127)) << ((word >> 7) - 1)) * quantum(bf)
                   for word in range(0x42fe, 0x4301)]
    assert [x for x in word_values if F(control["trim"]["lower"]) <= x <= F(control["trim"]["upper"])] == [F(255, 2)]


def reject(function):
    try:
        function()
    except (AssertionError, ValueError):
        return
    raise AssertionError("A corrupt evidence control was accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    domains = expected_domains()
    assert read(directory / "formats.json") == domains
    report = read(directory / "report.json")
    assert report["status"] == "passed" and report["revision"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for name, digest in report["sources"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    assert len(report["sources"]) == 6
    assert all(report[key] is False for key in
               ("general_proof_executed", "hardware_performance_measured", "neural_quality_measured"))
    for name, digest in report["table_hashes"].items():
        assert sha256((directory / name).read_bytes()).hexdigest() == digest
    with (directory / "scalars.csv").open(newline="") as handle:
        scalars = list(csv.DictReader(handle))
    with (directory / "pairs.csv").open(newline="") as handle:
        pairs = list(csv.DictReader(handle))
    oracle = Oracle(domains)
    scalar_counts = audit_table(scalars, domains, 1, oracle)
    pair_counts = audit_table(pairs, domains, 2, oracle)
    assert scalar_counts == report["scalars"] and pair_counts == report["pairs"]
    assert (scalar_counts["cases"], scalar_counts["source_occurrences"]) == (9472, 187840)
    assert (pair_counts["cases"], pair_counts["source_occurrences"]) == (43984, 1394256)
    triples = read(directory / "triples.json")
    specifications = [(name, bound, names) for name in ("bf16", "binary32")
                      for bound in (7, 127) for names in TRIPLES]
    triple_states = 0
    for row, (name, bound, names) in zip_longest(triples, specifications):
        domain = domains[name]
        box = [domain["fixtures"][key] for key in names]
        assert row["format"] == name and row["q"] == bound and row["names"] == list(names) and row["box"] == box
        expected_indices = list(product(*(range(lo, hi + 1) for lo, hi in box)))
        assert len(row["states"]) == len(expected_indices)
        for state, indices in zip(row["states"], expected_indices, strict=True):
            assert state["indices"] == list(indices)
            assert F(state["literal"]) == oracle.point(name, bound, indices)[1] * quantum(domain)
        worst = oracle.maximum(name, bound, box) * quantum(domain)
        assert F(row["literal"]) == F(row["result"]["error"]) == worst
        assert F(row["real"]) == real_upper(domain["units"], box, row["result"]["cover"], quantum(domain))
        assert F(row["real"]) >= worst and row["result"]["relation"] == "cartesian"
        result = row["result"]
        flat = dict(format=name, q=str(bound), cover="none" if result["cover"] is None else str(result["cover"]),
                    anchor=result["anchor_class"], error=result["error"], literal=row["literal"], real=row["real"],
                    midpoints=str(result["midpoint_queries"]), residuals=str(result["endpoint_residuals"]),
                    reads=str(result["interval_reads"]))
        for i, (lo, hi) in enumerate(box):
            flat.update({f"l{i}": str(lo), f"u{i}": str(hi)})
        check_row(flat, name, bound, box, oracle)
        triple_states += len(expected_indices)
    assert len(triples) == 24 and triple_states == 424
    control = read(directory / "controls.json")
    check_controls(control)
    first = next(row for row in scalars if F(row["error"]) > 0)
    changed = dict(first, error=str(F(first["error"]) + 1))
    box = [[int(first["l0"]), int(first["u0"])]]
    reject(lambda: check_row(changed, first["format"], int(first["q"]), box, oracle))
    missing = copy.deepcopy(domains)
    missing["bf16"]["units"].pop(1)
    reject(lambda: require(missing == expected_domains()))
    coupling = copy.deepcopy(control)
    coupling["alias"]["relation"] = "cartesian"
    reject(lambda: check_controls(coupling))
    target = domains["bf16"]["fixtures"]["sub_pos"]
    subnormal = next(row for row in scalars if row["format"] == "bf16" and row["q"] == "127"
                     and [int(row["l0"]), int(row["u0"])] == target)
    reject(lambda: check_row(dict(subnormal, literal="1"), "bf16", 127, [target], oracle))
    imports = dict(core="word_interval_envelopes" in sys.modules,
                   probe="probe_word_interval_envelopes" in sys.modules,
                   old_quantizer_helpers=any(name in sys.modules for name in
                       ("adaptive_adverse_sources", "quantizer_safety_composition", "guarded_dyadic_profiles")),
                   numpy="numpy" in sys.modules, torch="torch" in sys.modules)
    assert not any(imports.values())
    points = [dict(format=name, q=bound, indices=indices, cover=value[0], error_units=value[1])
              for (name, bound, indices), value in sorted(oracle.cache.items())]
    oracle_payload = dict(method="integer minimum-subnormal units; literal RNE codes; complete interval products",
                          point_records=points, scalar_counts=scalar_counts, pair_counts=pair_counts,
                          triples=dict(cases=24, source_occurrences=424))
    (directory / "oracle.json").write_text(json.dumps(oracle_payload, separators=(",", ":")) + "\n")
    audit = dict(status="passed", revision=report["revision"], scalars=scalar_counts, pairs=pair_counts,
                 triples=dict(cases=24, source_occurrences=424), literal_point_records=len(points),
                 corruptions_rejected=["changed-finite-bound", "omitted-admitted-word", "wrong-coupling", "subnormal-truth"],
                 forbidden_imports=imports, oracle_sha256=sha256((directory / "oracle.json").read_bytes()).hexdigest())
    (directory / "audit.json").write_text(json.dumps(audit, separators=(",", ":")) + "\n")
    print(json.dumps(audit))


def require(condition):
    assert condition


if __name__ == "__main__":
    main()
