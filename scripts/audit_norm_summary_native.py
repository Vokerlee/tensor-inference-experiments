"""Independent Fraction/ordered-word oracle for upward norm-envelope evidence."""

import argparse
from fractions import Fraction
from functools import cache
from hashlib import file_digest
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
INFINITY = 0x7F800000
EDGES = [0, 1, 2, 3, 0x007FFFFE, 0x007FFFFF, 0x00800000, 0x00800001,
         0x3F000000, 0x3F800000, 0x3FC00000, 0x40000000, 0x7EFFFFFF,
         0x7F000000, 0x7F7FFFFE, 0x7F7FFFFF]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@cache
def value(word):
    require(type(word) is int and 0 <= word < INFINITY, "nonnegative finite word required")
    exponent, significand = divmod(word, 1 << 23)
    if not exponent:
        return Fraction(significand, 1 << 149)
    significand += 1 << 23
    power = exponent - 150
    return Fraction(significand << power) if power >= 0 else Fraction(significand, 1 << -power)


def least_word(target, *, square=False):
    """Ordered binary search, independent of the producer integer quantizer."""
    require(isinstance(target, Fraction) and target >= 0, "nonnegative rational target required")
    lower, upper = 0, INFINITY
    while lower < upper:
        middle = (lower + upper) // 2
        candidate = value(middle)
        if (candidate * candidate if square else candidate) < target:
            lower = middle + 1
        else:
            upper = middle
    return lower


def binary(kind, left, right):
    for word in (left, right):
        require(type(word) is int and 0 <= word <= INFINITY, "nonnegative extended word required")
    require(kind in ("add", "multiply"), "unknown operation")
    if kind == "multiply":
        require(not ((left == 0 and right == INFINITY) or (right == 0 and left == INFINITY)),
                "zero times infinity excluded")
    if INFINITY in (left, right):
        return INFINITY
    return least_word(value(left) + value(right) if kind == "add" else value(left) * value(right))


def shape(ratio):
    require(ratio > 0, "positive shape ratio required")
    edge, level = Fraction(1), 0
    while ratio < edge:
        edge /= 2
        level += 1
    while ratio >= 2 * edge:
        edge *= 2
        level -= 1
    return level


def norm_profile(words):
    values = [value(word) for word in words]
    return [least_word(sum(values, Fraction())), max(words),
            least_word(sum((x * x for x in values), Fraction()), square=True)]


def bounds(coefficients, profiles):
    require(len(coefficients) == 3 and bool(profiles), "nonempty profile bank required")
    for word in coefficients:
        value(word)
    individuals, buckets = [], {}
    for index, profile in enumerate(profiles):
        require(len(profile) == 3, "profile length differs")
        decoded = [value(word) for word in profile]
        require(all(decoded) or not any(decoded), "partial zero profile excluded")
        products = [binary("multiply", a, b) for a, b in zip(coefficients, profile)]
        individuals.append(dict(profile=profile, products=products, minimum=min(products)))
        if decoded[0]:
            key = shape(decoded[1] / decoded[0]), shape(decoded[2] / decoded[0])
            buckets.setdefault(key, []).append(index)
    groups = []
    for key in sorted(buckets):
        members = buckets[key]
        maximum = [max(profiles[index][coordinate] for index in members) for coordinate in range(3)]
        products = [binary("multiply", a, b) for a, b in zip(coefficients, maximum)]
        groups.append(dict(cell=list(key), members=members, maxima=maximum,
                           products=products, minimum=min(products)))
    t, grouped = max(item["minimum"] for item in individuals), max((g["minimum"] for g in groups), default=0)
    twice = binary("multiply", 0x40000000, t)
    require(t <= grouped <= twice, "native dyadic bound failed")
    return dict(coefficients=coefficients, individuals=individuals, groups=groups,
                T=t, grouped=grouped, twice_T=twice, headroom=twice < INFINITY,
                dyadic_bound=True)


def integer_fraction(target):
    require(target.denominator == 1, "unexpected noninteger exact units")
    return str(target.numerator)


def expected_family(name):
    one, four = least_word(Fraction(1)), least_word(Fraction(4))
    if name == "overflow":
        a = least_word(Fraction(5 << 124))
        source = [a, a, a, 0]
        columns = [[one] * 4, [least_word(Fraction(11, 8))] * 2 + [least_word(Fraction(1, 4)), 0]]
    else:
        require(name in ("small-old", "small-new"), "unknown fixed family")
        source = [one] * 4 + [0] * 60
        second = [four] + [0] * 63 if name == "small-old" else [four] * 4 + [0] * 60
        columns = [[one] * 64, second]
    source_norms = norm_profile(source)
    coefficients = [source_norms[1], source_norms[0], source_norms[2]]
    profiles = [norm_profile(column) for column in columns]
    gamma = least_word(Fraction(1, 1 << 16))
    base = bounds(coefficients, profiles)
    early = bounds([binary("multiply", gamma, x) for x in coefficients], profiles)
    late = dict(individuals=[binary("multiply", gamma, item["minimum"]) for item in base["individuals"]],
                groups=[binary("multiply", gamma, item["minimum"]) for item in base["groups"]],
                T=binary("multiply", gamma, base["T"]), grouped=binary("multiply", gamma, base["grouped"]))
    late["twice_T"] = binary("multiply", 0x40000000, late["T"])
    late["headroom"] = base["headroom"] and late["twice_T"] < INFINITY
    late["factor_two"] = late["grouped"] <= late["twice_T"]
    actual = [sum((value(a) * value(b) for a, b in zip(source, column)), Fraction()) for column in columns]
    target = value(gamma) * max(actual)
    safe = lambda word: word == INFINITY or value(word) >= target
    result = dict(name=name, source=source, columns=columns, profiles=profiles, gamma=gamma, eta=0,
                  base=base, early=early, late=late,
                  receiving_units298=[integer_fraction(x * (1 << 298)) for x in actual],
                  scaled_target_units447=integer_fraction(target * (1 << 447)),
                  late_safe=safe(late["grouped"]), early_safe=safe(early["grouped"]),
                  bf16_entries=all(word & 0xFFFF == 0 for vector in [source, *columns] for word in vector))
    require(result["late_safe"] and result["early_safe"] and result["bf16_entries"], "family safety failed")
    if name == "overflow":
        require(base["T"] < INFINITY and base["grouped"] == late["grouped"] == INFINITY
                and early["grouped"] < INFINITY and not late["factor_two"]
                and len(base["groups"]) == 1, "overflow prediction failed")
        require(value(base["T"]) == 15 * (1 << 124) and all(x == value(base["T"]) for x in actual),
                "finite receiving maximum differs")
    else:
        require(late["headroom"] and late["factor_two"], "headroom control failed")
    return result


def verify_family(case):
    expected = expected_family(case["name"])
    require(case == expected, "family word, root, group or safety record differs")
    return expected


def audit_report(report):
    require(report["status"] == "complete" and report["failures"] == [], "incomplete producer result")
    require(report["edge_words"] == EDGES and len(report["operations"]) == 512, "fixed edge protocol changed")
    overflows = dict(add=0, multiply=0)
    index = 0
    for kind in ("add", "multiply"):
        for left in EDGES:
            for right in EDGES:
                exact = value(left) + value(right) if kind == "add" else value(left) * value(right)
                rounded = binary(kind, left, right)
                doubled, scaled = least_word(2 * exact), binary("multiply", 0x40000000, rounded)
                expected = dict(kind=kind, left=left, right=right, result=rounded,
                                exact_units298=integer_fraction(exact * (1 << 298)),
                                twice_exact=doubled, scaled_result=scaled, dyadic_bound=doubled <= scaled)
                require(report["operations"][index] == expected and expected["dyadic_bound"],
                        "operation or upward rounding word differs")
                overflows[kind] += rounded == INFINITY
                index += 1
    require([case["name"] for case in report["families"]] == ["small-old", "small-new", "overflow"],
            "fixed family list differs")
    families = [verify_family(case) for case in report["families"]]
    controls = report["controls"]
    z, gamma = 0x7F000000, least_word(Fraction(1, 1 << 16))
    expected = dict(z=z, gamma=gamma, scaled_z=INFINITY, late=INFINITY,
                    scaled_early=least_word(Fraction(1 << 112)))
    require(controls["overflow"] == expected, "overflow countercontrol differs")
    require(controls["underflow"] == dict(eta=1, rho=0x3FC00000, rounded_product=2,
                                        comparison_numerator=3, comparison_denominator=2), "underflow countercontrol differs")
    require(value(2) > Fraction(3, 2) * value(1), "underflow separation failed")
    return dict(status="complete", oracle="Fraction ordered-word search; no producer imports",
                operations=512, dyadic_checks=512, overflow_results=overflows,
                families=[dict(name=case["name"], base_T=case["base"]["T"],
                               base_group=case["base"]["grouped"], groups=len(case["base"]["groups"]),
                               late_group=case["late"]["grouped"], early_group=case["early"]["grouped"],
                               late_factor_two=case["late"]["factor_two"],
                               late_safe=case["late_safe"], early_safe=case["early_safe"])
                          for case in families], prepared_root_fields=9, controls=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "report.json").read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(report["provenance"]["experiments"] == dict(commit=commit, dirty=False), "source revision differs")
    for name, expected in report["provenance"]["source_sha256"].items():
        require(Path(name).name == name, "invalid source path")
        with (ROOT / "scripts" / name).open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == expected, "source hash differs")
    result = audit_report(report)
    (directory / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
