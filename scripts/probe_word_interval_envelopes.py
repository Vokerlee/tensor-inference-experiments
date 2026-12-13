"""Preserve complete frozen scalar/box domains and finite-source envelopes."""

import argparse
import csv
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

from word_interval_envelopes import SourceFormat, power, worst_error

ROOT = Path(__file__).resolve().parents[1]
FILES = ("scripts/word_interval_envelopes.py", "scripts/probe_word_interval_envelopes.py",
         "scripts/audit_word_interval_envelopes.py", "tests/test_word_interval_envelopes.py",
         ".github/workflows/word-interval-envelopes.yml", "scripts/research_log_capsule.py")
SMALL = (("toy2", 2, -1, 1, (1,)), ("toy3", 3, -1, 1, (1, 3)),
         ("toy4", 4, -1, 1, (1, 3, 5, 7)), ("toy3single", 3, 0, 0, (1, 3)))
TRIPLES = (("q127_pos", "half", "H"), ("q7_pos", "half", "H"),
           ("sub_both", "normal_pos", "top_pos"), ("zero", "zero", "zero"),
           ("q127_pos", "q127_neg", "zero"), ("q7_pos", "q7_pos", "q7_pos"))


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def native_units(rank, precision):
    magnitude = abs(rank)
    fraction_bits = precision - 1
    exponent, mantissa = divmod(magnitude, 1 << fraction_bits)
    units = mantissa if exponent == 0 else ((1 << fraction_bits) + mantissa) << (exponent - 1)
    return -units if rank < 0 else units


def domains():
    result = {}
    for name, precision, minimum, maximum, queries in SMALL:
        positive = list(range(1, 1 << (precision - 1)))
        for exponent in range(maximum - minimum + 1):
            positive.extend(m << exponent for m in range(1 << (precision - 1), 1 << precision))
        result[name] = dict(precision=precision, minimum=minimum, maximum=maximum,
                            queries=queries, units=[-u for u in reversed(positive)] + [0] + positive,
                            fixtures=None, ranks=None)
    for name, precision in (("bf16", 8), ("binary32", 24)):
        fraction_bits = precision - 1
        normal = 1 << fraction_bits
        top = (255 << fraction_bits) - 1
        centre7, centre127 = (0x4060, 0x427e) if precision == 8 else (0x40600000, 0x427e0000)
        half, high = (0x3f00, 0x4280) if precision == 8 else (0x3f000000, 0x42800000)
        fixtures = dict(zero=(0, 0), sub_pos=(0, 3), sub_neg=(-3, 0), sub_both=(-3, 3),
                        normal_pos=(normal - 1, normal + 1), normal_neg=(-normal - 1, -normal + 1),
                        top_pos=(top - 2, top), top_neg=(-top, -top + 2),
                        q7_pos=(centre7 - 1, centre7 + 1), q7_neg=(-centre7 - 1, -centre7 + 1),
                        q127_pos=(centre127 - 1, centre127 + 1), q127_neg=(-centre127 - 1, -centre127 + 1),
                        half=(half, half), H=(high, high))
        ranks = sorted({rank for lower, upper in fixtures.values() for rank in range(lower, upper + 1)})
        indices = {rank: index for index, rank in enumerate(ranks)}
        result[name] = dict(precision=precision, minimum=-126, maximum=127, queries=(7, 127),
                            units=[native_units(rank, precision) for rank in ranks], ranks=ranks,
                            fixtures={key: (indices[lo], indices[hi]) for key, (lo, hi) in fixtures.items()})
    return result


@lru_cache(None)
def literal_step(maximum, bound):
    if not maximum:
        return None
    step = F(1)
    while bound * step < maximum:
        step *= 2
    while bound * step / 2 >= maximum:
        step /= 2
    return step


@lru_cache(None)
def literal_error(values, bound):
    step = literal_step(max(map(abs, values)), bound)
    return F(0) if step is None else max(abs(value - round(value / step) * step) for value in values)


def real_error(box, bound):
    step = literal_step(max(max(abs(lo), abs(hi)) for lo, hi in box), bound)
    if step is None:
        return F(0)
    errors = []
    for left, right in box:
        ratio = left / step - F(1, 2)
        midpoint = (-(-ratio.numerator // ratio.denominator) + F(1, 2)) * step
        errors.append(step / 2 if midpoint <= right else
                      max(abs(x - round(x / step) * step) for x in (left, right)))
    return max(errors)


def intervals(domain):
    if domain["fixtures"] is not None:
        return list(domain["fixtures"].values())
    return [(lo, hi) for lo in range(len(domain["units"])) for hi in range(lo, len(domain["units"]))]


def result_for(domain, indices, bound):
    source = SourceFormat(domain["precision"], domain["minimum"], domain["maximum"])
    values = tuple(unit * source.quantum for unit in domain["units"])
    box = tuple((values[lo], values[hi]) for lo, hi in indices)
    observed = worst_error(source, box, bound)
    states = product(*(range(lo, hi + 1) for lo, hi in indices))
    literal = max(literal_error(tuple(values[i] for i in state), bound) for state in states)
    real = real_error(box, bound)
    if observed["error"] != literal or real < literal:
        raise ValueError(f"Envelope mismatch: {source}, {bound}, {indices}, {observed}, {literal}")
    return observed, literal, real


def write_table(path, family, dimension):
    header = ["format", "q"] + [field for i in range(dimension) for field in (f"l{i}", f"u{i}")]
    header += ["cover", "anchor", "error", "literal", "real", "midpoints", "residuals", "reads"]
    count = occurrences = gaps = 0
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for name, domain in family.items():
            if dimension == 2 and name not in ("toy2", "toy3single", "bf16", "binary32"):
                continue
            choices = intervals(domain)
            for bound in domain["queries"]:
                for indices in product(choices, repeat=dimension):
                    result, literal, real = result_for(domain, indices, bound)
                    writer.writerow([name, bound, *(i for interval in indices for i in interval),
                                     "none" if result["cover"] is None else result["cover"],
                                     result["anchor_class"], str(result["error"]), str(literal), str(real),
                                     result["midpoint_queries"], result["endpoint_residuals"], result["interval_reads"]])
                    count += 1
                    size = 1
                    for lo, hi in indices:
                        size *= hi - lo + 1
                    occurrences += size
                    gaps += real > literal
    return dict(cases=count, source_occurrences=occurrences, strict_real_hull_gaps=gaps)


def triple_table(family):
    rows = []
    for name in ("bf16", "binary32"):
        domain = family[name]
        source = SourceFormat(domain["precision"], -126, 127)
        values = [unit * source.quantum for unit in domain["units"]]
        for bound in domain["queries"]:
            for names in TRIPLES:
                indices = [domain["fixtures"][key] for key in names]
                result, literal, real = result_for(domain, indices, bound)
                result = dict(result, error=str(result["error"]))
                states = [dict(indices=state, literal=str(literal_error(tuple(values[i] for i in state), bound)))
                          for state in product(*(range(lo, hi + 1) for lo, hi in indices))]
                rows.append(dict(format=name, q=bound, names=names, box=indices, result=result,
                                 literal=str(literal), real=str(real), states=states))
    return rows


def controls():
    bf = SourceFormat(8, -126, 127)
    rejected = []
    for label, source, box, bound, relation in (
            ("precision", SourceFormat(3, -1, 1), [(F(7, 4), F(3))], 5, "cartesian"),
            ("even", SourceFormat(5, -1, 1), [(F(3, 2), F(17, 8))], 2, "cartesian"),
            ("locked", bf, [(F(253, 4), F(255, 4))] * 2, 127, "locked"),
            ("unverified", bf, [(F(0), F(1))], 127, "unverified"),
            ("sparse", bf, [(F(253, 4), F(64))], 127, "sparse")):
        try:
            worst_error(source, box, bound, source_relation=relation)
        except ValueError:
            rejected.append(label)
        else:
            raise ValueError(f"Missing admission rejection: {label}")
    j = (F(253, 4), F(127, 2), F(255, 4))
    return dict(rejected=rejected,
                alias=dict(relation="locked", values=list(map(str, j)),
                           locked=str(max(literal_error((z, z), 127) for z in j)),
                           independent=str(max(literal_error(values, 127) for values in product(j, repeat=2)))),
                precision=dict(values=["7/4", "2", "5/2", "3"], q=5, actual="1/4", coarse="0"),
                peak=dict(values=["2", "3"], step="1", actual="0", real="1/2"),
                even=dict(lower="3/2", upper="17/8", q=2, actual="1/2", coarse="1/8"),
                sparse=dict(values=["253/4", "64"], q=127, actual="1/4", coarse="0"),
                trim=dict(lower="509/4", upper="511/4", admitted=list(map(str, bf.trim(F(509, 4), F(511, 4))))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status="started", revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  python=platform.python_version(), sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  general_proof_executed=False, hardware_performance_measured=False, neural_quality_measured=False)
    save(output / "report.json", report)
    try:
        family = domains()
        save(output / "formats.json", family)
        scalar = write_table(output / "scalars.csv", family, 1)
        pairs = write_table(output / "pairs.csv", family, 2)
        triples = triple_table(family)
        save(output / "triples.json", triples)
        save(output / "controls.json", controls())
        assert scalar["cases"] == 9472 and scalar["source_occurrences"] == 187840
        assert pairs["cases"] == 43984 and pairs["source_occurrences"] == 1394256
        assert len(triples) == 24 and sum(len(row["states"]) for row in triples) == 424
        report.update(status="passed", scalars=scalar, pairs=pairs, triples=dict(cases=24, source_occurrences=424),
                      table_hashes={name: sha256((output / name).read_bytes()).hexdigest()
                                    for name in ("formats.json", "scalars.csv", "pairs.csv", "triples.json", "controls.json")})
    except Exception as error:
        report.update(status="failed", failure=repr(error))
        raise
    finally:
        save(output / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
