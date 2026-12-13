"""Independent bitfield/codebook and exhaustive-partition evidence auditor.

Imports neither the candidate observers nor their producer. Exact distances
are checked against decoded finite values, not the proposed decomposition.
"""

import argparse
import base64
from bisect import bisect_left
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import struct
import subprocess

PARAMETERS = dict(e4m3fn=(4, -9, 448), e5m2=(3, -16, 57344),
                  symmetric_int4=(3, 0, 7), symmetric_int8=(7, 0, 127))


def binary(exponent):
    return F(1 << exponent) if exponent >= 0 else F(1, 1 << -exponent)


def rational(value):
    assert isinstance(value, list) and len(value) == 2
    assert all(type(v) is int for v in value) and value[1] > 0
    return F(*value)


def unpacked(value, code):
    data = base64.b64decode(value, validate=True)
    width = struct.calcsize(code)
    assert len(data) % width == 0
    return list(struct.unpack("<" + code * (len(data) // width), data))


def source(word):
    assert type(word) is int and 0 <= word <= 65535
    exponent, trailing = (word >> 7) & 255, word & 127
    assert exponent != 255
    magnitude = trailing * binary(-133) if not exponent else (128 + trailing) * binary(exponent - 134)
    return -magnitude if word & 0x8000 else magnitude


@lru_cache(maxsize=None)
def codebook(name):
    if name.startswith("symmetric_int"):
        maximum = PARAMETERS[name][2]
        return tuple(F(v) for v in range(-maximum, maximum + 1))
    values = set()
    for word in range(256):
        if name == "e4m3fn":
            exponent, trailing = (word >> 3) & 15, word & 7
            if exponent == 15 and trailing == 7:
                continue
            value = trailing * binary(-9) if not exponent else (8 + trailing) * binary(exponent - 10)
        else:
            assert name == "e5m2"
            exponent, trailing = (word >> 2) & 31, word & 3
            if exponent == 31:
                continue
            value = trailing * binary(-16) if not exponent else (4 + trailing) * binary(exponent - 17)
        values.add(-value if word & 128 else value)
    assert len(values) == (253 if name == "e4m3fn" else 247)
    return tuple(sorted(values))


def nearest(value, ordered):
    index = bisect_left(ordered, value)
    choices = ordered[max(0, index - 1):min(len(ordered), index + 1)]
    return min(abs(value - candidate) for candidate in choices)


@lru_cache(maxsize=65536)
def direct_error(values, name, scale):
    step = binary(scale)
    return max((nearest(x / step, codebook(name)) * step for x in values), default=F(0))


def grid(value, exponent):
    step = binary(exponent)
    quotient = value / step
    floor = quotient.numerator // quotient.denominator
    return min(abs(value - floor * step), abs(value - (floor + 1) * step))


@lru_cache(maxsize=None)
def significant_book(precision, exponent):
    return tuple(m * binary(exponent - precision + 1)
                 for m in range(1 << (precision - 1), (1 << precision) + 1))


def significant_loss(value, precision):
    value = abs(value)
    if not value:
        return F(0)
    converted = float(value)
    assert F(converted) == value
    exponent = math.frexp(converted)[1] - 1
    return nearest(value, significant_book(precision, exponent))


def ceiling(value):
    assert value > 0
    exponent = 0
    while binary(exponent) < value:
        exponent += 1
    while binary(exponent - 1) >= value:
        exponent -= 1
    return exponent


def fresh(values, name):
    maximum = max(map(abs, values), default=F(0))
    return ceiling(maximum / PARAMETERS[name][2]) if maximum else 0


def check_source_binding(words):
    assert words == [w for w in range(65536) if ((w >> 7) & 255) != 255]


def check_class(record):
    name, mantissa, exponent, error = record
    assert rational(error) == direct_error((mantissa * binary(exponent),), name, 0)


def check_fields(values, epsilon, failure, precision):
    if failure == 32767 or failure is None:
        assert max(map(abs, values), default=F(0)) <= epsilon
    else:
        assert type(failure) is int and -132 <= failure <= 129
        assert max(grid(x, failure - 1) for x in values) <= epsilon
        assert max(grid(x, failure) for x in values) > epsilon
    assert type(precision) is int and 1 <= precision <= 8
    assert max((significant_loss(x, precision) for x in values), default=F(0)) <= epsilon
    if precision > 1:
        assert max(significant_loss(x, precision - 1) for x in values) > epsilon


def check_profile(values, record, *, ratio=3758096384, precisions=(3, 4), guard=False):
    maximum = max(map(abs, values), default=F(0))
    assert record["ratio"] == ratio and rational(record["maximum"]) == maximum
    assert record["fine_guard"] is guard
    low = ceiling(maximum / ratio) - guard if maximum else 0
    high = ceiling(2 * maximum) if maximum else 0
    assert record["lower"] == low
    assert list(map(rational, record["errors"])) == [
        max(grid(x, k) for x in values) for k in range(low, high)]
    assert record["precision_losses"] == [[p, [e.numerator, e.denominator]]
        for p in precisions for e in [max(significant_loss(x, p) for x in values)]]


def check_query(values, record, epsilons):
    expected = direct_error(values, record["book"], record["scale"])
    assert rational(record["error"]) == rational(record["late"]) == expected
    assert record["fixed"] == [expected <= epsilon for epsilon in epsilons]


def partition_cost(values, modes):
    """Exhaustive recursive plans, intentionally not the candidate residual DP."""
    if not values:
        return 0
    costs = [1 + partition_cost(values[1:], modes)]
    for name, capacity, price in modes:
        for length in range(1, min(len(values), capacity) + 1):
            group = values[:length]
            if direct_error(group, name, fresh(group, name)) <= binary(-26):
                costs.append(price + partition_cost(values[length:], modes))
    return min(costs)


def check_packet(record, alphabet, unit_modes, weighted_modes):
    values = tuple(alphabet[key] for key in record["word"])
    for field, modes in (("unit_issue", unit_modes), ("weighted", weighted_modes)):
        expected = [partition_cost(values[:i], modes) for i in range(len(values) + 1)]
        actual = record[field]
        assert actual["prefixes"] == expected
        assert actual["increments"] == [b - a for a, b in zip(expected, expected[1:])]
        for i, observed in enumerate(actual["eligibility"], 1):
            assert observed == [[direct_error(values[i-length:i], name,
                fresh(values[i-length:i], name)) <= binary(-26)
                for length in range(1, min(capacity, i) + 1)]
                for name, capacity, _ in modes]
    assert record["one_bit_cost"] == record["unit_issue"]["prefixes"][-1]
    fixed = 0
    for i in range(0, len(values), 2):
        group = values[i:i+2]
        valid = any(direct_error(group, name, fresh(group, name)) <= binary(-26)
                    for name, _, _ in unit_modes)
        fixed += 1 if valid else len(group)
    assert record["fixed_pair_cost"] == fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    classes = json.loads((folder / "classes.json").read_text())
    expected = [(name, sign * m, d) for name, (_, g, maximum) in list(PARAMETERS.items())[:2]
                for d in range(g - 9, maximum.bit_length() - 5)
                for m in range(128, 256) for sign in (-1, 1)]
    actual = [(name, m, d) for name, m, d, _ in classes if m]
    assert actual == expected and len(classes) == 14850
    assert [(name, m, d) for name, m, d, _ in classes if not m] == [
        ("e4m3fn", 0, 0), ("e5m2", 0, 0)]
    for record in classes:
        check_class(record)
    fixed = json.loads((folder / "fixed.json").read_text())
    words = unpacked(fixed["words"], "H")
    check_source_binding(words)
    epsilons = [binary(-26), F(3, 8)]
    for record, epsilon in zip(fixed["observations"], epsilons, strict=True):
        assert rational(record["epsilon"]) == epsilon
        failures = unpacked(record["failures"], "h")
        precisions = unpacked(record["precisions"], "B")
        for word, failure, precision in zip(words, failures, precisions, strict=True):
            check_fields((source(word),), epsilon, failure, precision)
    blocks = json.loads((folder / "blocks.json").read_text())
    expected_blocks = [(F(0),), (F(1), binary(-25)), (F(1), F(9, 8)),
        (binary(-25), F(9, 8)), (-F(1), -binary(-25)), (-F(1), -F(9, 8)),
        (-binary(-25), -F(9, 8)), (F(225, 32), F(1, 2)),
        (F(225, 32), F(3, 4)),
        (binary(-133), 127 * binary(-133), binary(-126), 255 * binary(120))]
    assert [tuple(map(rational, r["source"])) for r in blocks["blocks"]] == expected_blocks
    query_count = restriction_count = 0
    for record in blocks["blocks"]:
        values = tuple(map(rational, record["source"]))
        check_profile(values, record["late"])
        assert record["merged_late"] == record["late"]
        for item, epsilon in zip(record["fixed"], epsilons, strict=True):
            state = item["state"]
            assert rational(state["epsilon"]) == epsilon
            assert rational(state["maximum"]) == max(map(abs, values))
            check_fields(values, epsilon, state["failure"], state["required_precision"])
            assert state == item["merged"] == item["idempotent"]
        assert [(q["book"], q["scale"]) for q in record["queries"]] == [
            (name, fresh(values, name) + shift) for name in PARAMETERS for shift in range(-2, 3)]
        for query in record["queries"]:
            check_query(values, query, epsilons)
            query_count += 1
        assert [(r[0], r[1]) for r in record["restrictions"]] == [
            (mask, name) for mask in range(1, 1 << len(values)) for name in PARAMETERS]
        for mask, name, child_scale, child_error, parent_scale, parent_error in record["restrictions"]:
            child = tuple(x for i, x in enumerate(values) if mask & (1 << i))
            assert child_scale == fresh(child, name) and parent_scale == fresh(values, name)
            assert rational(child_error) == direct_error(child, name, child_scale)
            assert rational(parent_error) == direct_error(values, name, parent_scale)
            assert rational(child_error) <= rational(parent_error)
            restriction_count += 1
    collision = blocks["missing_query_collision"]
    assert collision[0]["covered"] == collision[1]["covered"]
    assert collision[0]["precision3"] == collision[1]["precision3"]
    for record, expected_error in zip(collision, (F(1, 2), F(1, 4)), strict=True):
        values = tuple(map(rational, record["source"]))
        check_profile(values, record["covered"], ratio=7, precisions=())
        assert rational(record["precision3"]) == max(significant_loss(x, 3) for x in values)
        assert record["refused"] and rational(record["guarded_error"]) == expected_error
        assert direct_error(values, "symmetric_int4", 0) == expected_error
    packets = json.loads((folder / "packets.json").read_text())
    alphabet = {key: rational(value) for key, value in packets["alphabet"].items()}
    assert alphabet == dict(A=binary(-25), B=F(9, 8), C=F(1), D=F(0))
    expected_packet_words = ["".join(w) for n in range(1, 6) for w in product(alphabet, repeat=n)] + ["ABBAAB", "DDDDDD"]
    assert [r["word"] for r in packets["rows"]] == expected_packet_words
    assert packets["unit_modes"] == [["e4m3fn", 2, 1], ["e5m2", 2, 1]]
    assert packets["weighted_modes"] == [["e4m3fn", 4, 3], ["e5m2", 3, 2]]
    for record in packets["rows"]:
        check_packet(record, alphabet, packets["unit_modes"], packets["weighted_modes"])
    witness = packets["rows"][-2]
    assert witness["unit_issue"]["prefixes"][-1] == 4 and witness["fixed_pair_cost"] == 6
    rejected = []
    bad_words = words.copy()
    bad_words[0] = 1
    bad_class = deepcopy(classes[0])
    bad_class[3][0] += bad_class[3][1]
    checks = {
        "source_binding": lambda: check_source_binding(bad_words),
        "grid_threshold": lambda: check_fields((F(0),), epsilons[0], 0, 1),
        "precision_threshold": lambda: check_fields((F(0),), epsilons[0], None, 2),
        "representation_error": lambda: check_class(bad_class),
    }
    bad_query = deepcopy(blocks["blocks"][0]["queries"][0])
    bad_query["late"] = [1, 1]
    checks["profile_query"] = lambda: check_query((F(0),), bad_query, epsilons)
    bad_packet = deepcopy(witness)
    bad_packet["unit_issue"]["prefixes"][-1] += 1
    checks["packet_cost"] = lambda: check_packet(bad_packet, alphabet, packets["unit_modes"], packets["weighted_modes"])
    for name, check in checks.items():
        try:
            check()
        except AssertionError:
            rejected.append(name)
        else:
            raise AssertionError("corruption was accepted: " + name)
    report = json.loads((folder / "report.json").read_text())
    root = Path(__file__).resolve().parents[1]
    assert set(report["source_sha256"]) == {
        "scripts/floating_observations.py", "scripts/numerical_packet_values.py",
        "scripts/probe_floating_observations.py", "scripts/audit_floating_observations.py",
        "tests/test_floating_observations.py", ".github/workflows/floating-observations.yml",
        "scripts/directed_packing.py", "scripts/research_log_capsule.py"}
    assert report["reduced_classes"] == 14850 and report["source_observations"] == 130560
    assert report["finite_bf16_words"] == 65280 and report["blocks"] == len(expected_blocks)
    assert report["packet_words"] == len(expected_packet_words)
    assert list(map(rational, report["fixed_tolerances"])) == epsilons
    assert report["source_revision"] == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    for name, digest in report["source_sha256"].items():
        assert sha256((root / name).read_bytes()).hexdigest() == digest
    result = dict(status="passed", reduced_classes=len(classes), source_observations=2 * len(words),
        block_queries=query_count, restrictions=restriction_count, packet_words=len(packets["rows"]),
        corruption_rejections=rejected, native_cast_or_accumulation_claim=False,
        hardware_time_or_energy_claim=False)
    (folder / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
