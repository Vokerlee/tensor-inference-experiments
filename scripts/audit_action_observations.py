"""Independent audit of conditional action states, work records and witnesses.

Reuses only the prior independent bitfield oracle and the immutable seed.
Imports neither the new candidates nor their producer. No hardware-cost claim.
"""

import argparse
import base64
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import zipfile

from audit_floating_observations import (
    binary, direct_error, grid, rational, significant_loss, source, unpacked,
)


ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "reports/statistics/2026-12-14-floating-observations/evidence.zip"
SEED_HASH = "3faf912ebbba2f855e4cc58dedfb584c4f8a3194397360f3449ef4067a274da8"
FORMATS = ("e4m3fn", "e5m2")
SCALES = tuple(range(-170, 161))
ORACLE_ROWS = {}


def ceiling(value):
    exponent = math.frexp(float(value))[1]
    while binary(exponent) < value:
        exponent += 1
    while binary(exponent - 1) >= value:
        exponent -= 1
    return exponent


def intervals(record):
    assert isinstance(record, list) and len(record) == 2
    c, shape = record
    assert type(c) is type(shape) is int
    if shape in (62, 63):
        assert c == 0
        return ((None, None), (None, None)) if shape == 62 else (None, None)
    assert -141 <= c <= 120 and 0 <= shape <= 48
    if shape <= 18:
        return ((c, c + shape), (c, c + shape + 14))
    if shape <= 33:
        return ((c, c + shape - 19), None)
    if shape <= 47:
        return (None, (c, c + shape - 34))
    return ((c, None), (c, None))


def contains(interval, name, scale):
    coordinate = scale + (7 if name == FORMATS[1] else 0)
    return (interval is not None
            and (interval[0] is None or interval[0] <= coordinate)
            and (interval[1] is None or coordinate <= interval[1]))


def check_native(record, seed):
    assert record["seed_sha256"] == SEED_HASH
    words = unpacked(seed["words"], "H")
    assert words == [w for w in range(65536) if ((w >> 7) & 255) != 255]
    assert record["word_count"] == len(words)
    assert len(record["observations"]) == len(seed["observations"]) == 2
    for row, prior in zip(record["observations"], seed["observations"], strict=True):
        assert row["epsilon"] == prior["epsilon"]
        cs, shapes = unpacked(row["c"], "h"), unpacked(row["shape"], "B")
        bs, ps = unpacked(prior["failures"], "h"), unpacked(prior["precisions"], "B")
        assert len(cs) == len(shapes) == len(bs) == len(ps) == len(words)
        for word, c, shape, b, p in zip(words, cs, shapes, bs, ps, strict=True):
            maximum = abs(source(word))
            if not maximum:
                expected = ((None, None), (None, None))
            else:
                lower = ceiling(maximum / 448)
                expected = []
                for precision, extra in ((4, 8), (3, 22)):
                    upper = None if b == 32767 else b + extra
                    expected.append(None if p > precision or (upper is not None and lower > upper)
                                    else (lower, upper))
                expected = tuple(expected)
            assert intervals([c, shape]) == expected
    return len(words) * len(record["observations"])


@lru_cache(maxsize=4096)
def oracle(values, epsilon):
    maximum = max(map(abs, values), default=F(0))
    answers = tuple(tuple(maximum <= bound * binary(a)
                          and direct_error(values, name, a) <= epsilon for a in SCALES)
                    for name, bound in ((FORMATS[0], 448), (FORMATS[1], 57344)))
    ORACLE_ROWS[(values, epsilon)] = answers
    return answers


def checked_values(record):
    values = tuple(map(rational, record["source"]))
    for value in values:
        assert abs(value) <= 255 * binary(120)
        assert (value / binary(-133)).denominator == 1
        if value:
            exponent = math.frexp(float(abs(value)))[1] - 8
            assert (abs(value) / binary(exponent)).denominator == 1
    return values, rational(record["epsilon"])


def check_state(record, values, epsilon):
    values = tuple(sorted(set(values)))
    expected = oracle(values, epsilon)
    observed = intervals(record)
    for index, name in enumerate(FORMATS):
        assert [contains(observed[index], name, a) for a in SCALES] == list(expected[index])
    return expected


def check_runs(record):
    values, epsilon = checked_values(record)
    assert [run["chunk_size"] for run in record["runs"]] == [1, 2, 64, 128]
    enabled, complete, prefixes = 0, 0, 0
    final = None
    for run in record["runs"]:
        end, prior = 0, (None, None)
        for entry in run["trace"]:
            assert entry["start"] == end
            stop = min(end + run["chunk_size"], len(values))
            assert entry["stop"] == stop and stop > end
            amount = stop - end
            active = prior != (None, None) or end == 0
            assert entry["range_values"] == entry["grid_values"] == (amount if active else 0)
            assert entry["complete_precision_values"] == (2 * amount if active else 0)
            assert entry["current_chunk_values"] == amount
            for key in ("precision3_values", "precision4_values"):
                assert type(entry[key]) is int and entry[key] in (0, amount)
                assert active or entry[key] == 0
            check_state(entry["state"], values[:stop], epsilon)
            prior = intervals(entry["state"])
            enabled += entry["precision3_values"] + entry["precision4_values"]
            complete += entry["complete_precision_values"]
            prefixes += 1
            end = stop
        assert end == len(values)
        check_state(run["state"], values, epsilon)
        assert run["state"] == run["merged"]
        if final is not None:
            assert run["state"] == final
        final = run["state"]
    return enabled, complete, prefixes


def check_policies(record):
    values, epsilon = checked_values(record)
    direct = oracle(tuple(sorted(set(values))), epsilon)
    for policy in record["policies"]:
        priority = policy["priority"]
        assert sorted(priority) == sorted(FORMATS)
        expected = None
        for name in priority:
            support = record["support"][name][policy["menu"]]
            assert all(type(a) is int and a in SCALES for a in support)
            if any(direct[FORMATS.index(name)][a + 170] for a in support):
                expected = name
                break
        selected = policy["selected"]
        assert (selected[0] if selected else None) == expected
        for name in FORMATS:
            support = record["support"][name][policy["menu"]]
            pruned = policy["pruned"][name]
            assert sorted(set(pruned)) == pruned and set(pruned) <= set(support)
            log = math.frexp(float(epsilon))[1] - 1
            minimum = max(-132, log + 2) + (22 if name == FORMATS[1] else 8)
            assert len(pruned) <= (max(0, 120 - minimum + 1) if minimum <= 120 else 1) + 2
            answers = direct[FORMATS.index(name)]
            assert any(answers[a + 170] for a in support) == any(answers[a + 170] for a in pruned)
        if selected:
            name, a = selected
            assert type(a) is int and a in policy["pruned"][name]
            assert direct[FORMATS.index(name)][a + 170]


def rejection(check, value):
    try:
        check(value)
    except (AssertionError, ValueError, KeyError, IndexError):
        return
    raise AssertionError("corrupted evidence was accepted")


def check_joins(rows, records):
    groups = {}
    for index, record in enumerate(records):
        if len(record["source"]) <= 5:
            groups.setdefault(tuple(record["epsilon"]), []).append(index)
    selections = [selection for group in groups.values() for size in (2, 3)
                  for selection in product(group, repeat=size)]
    assert len(rows) == len(selections)
    for (indices, state), expected in zip(rows, selections, strict=True):
        assert tuple(indices) == expected
        values = tuple(x for index in indices for x in checked_values(records[index])[0])
        check_state(state, values, rational(records[indices[0]]["epsilon"]))


def check_counterexamples(records):
    rows = {row["name"]: row for row in records if row["name"].startswith(("transform_", "delete_"))}
    def fields(values, epsilon):
        maximum = max(map(abs, values))
        failure = next((k for k in range(-140, 131)
                        if max(grid(x, k) for x in values) > epsilon), None)
        precision = next(p for p in range(1, 9)
                         if max(significant_loss(x, p) for x in values) <= epsilon)
        return maximum, failure, precision
    d, epsilon = checked_values(rows["transform_D"])
    e, other_epsilon = checked_values(rows["transform_E"])
    assert epsilon == other_epsilon == F(1, 16)
    assert d == (F(3, 2),) and e == (F(3, 2), F(17, 16))
    assert fields(d, epsilon) == fields(e, epsilon)
    doubled_d = checked_values(rows["transform_2D"])[0]
    doubled_e = checked_values(rows["transform_2E"])[0]
    assert doubled_d == tuple(2 * x for x in d) and doubled_e == tuple(2 * x for x in e)
    assert any(oracle(tuple(sorted(set(doubled_d))), epsilon)[0])
    assert not any(any(a) for a in oracle(tuple(sorted(set(doubled_e))), epsilon))
    d, epsilon = checked_values(rows["delete_D"])
    e, other_epsilon = checked_values(rows["delete_E"])
    assert epsilon == other_epsilon == binary(-26)
    assert d == (F(17, 8), F(1)) and e == (F(17, 8), F(9, 8))
    assert fields(d, epsilon) == fields(e, epsilon)
    assert all(any(a) for a in oracle(d[1:], epsilon))
    tail = oracle(e[1:], epsilon)
    assert any(tail[0]) and not any(tail[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    assert sha256(SEED.read_bytes()).hexdigest() == SEED_HASH
    with zipfile.ZipFile(SEED) as archive:
        seed = json.loads(archive.read("fixed.json"))
        prior_report = json.loads(archive.read("report.json"))
    report = json.loads((args.directory / "report.json").read_text())
    assert report["seed_sha256"] == SEED_HASH
    assert report["old_source_bindings"] == prior_report["source_sha256"]
    assert report["source_revision"] == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    for name, digest in (report["files"] | report["old_source_bindings"]).items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    native = json.loads((args.directory / "native.json").read_text())
    native_count = check_native(native, seed)
    records = json.loads((args.directory / "streams.json").read_text())
    assert report["fixtures"] == len(records)
    enabled = complete = prefixes = 0
    for record in records:
        a, b, c = check_runs(record)
        enabled, complete, prefixes = enabled + a, complete + b, prefixes + c
        check_policies(record)
    merged = json.loads((args.directory / "joins.json").read_text())
    assert len(merged) == report["joins"]
    check_joins(merged, records)
    check_counterexamples(records)
    naive_failures = []
    for row in records:
        if row["name"] != "tiny_tail_support":
            continue
        epsilon = rational(row["epsilon"])
        exponent = math.frexp(float(epsilon))[1] - 1
        for policy in row["policies"]:
            if policy["menu"] not in ("lower_tail", "upper_tail"):
                continue
            for name in FORMATS:
                floor = max(-132, exponent + 2) + (22 if name == FORMATS[1] else 8)
                shift = 7 if name == FORMATS[1] else 0
                assert floor <= 120
                assert not any(floor <= a + shift <= 120
                               for a in row["support"][name][policy["menu"]])
            assert policy["selected"] is not None
            naive_failures.append(dict(epsilon=row["epsilon"], menu=policy["menu"], priority=policy["priority"]))
    assert len(naive_failures) == 8
    bad = deepcopy(native)
    bad["seed_sha256"] = "0" * 64
    rejection(lambda row: check_native(row, seed), bad)
    bad = deepcopy(native)
    encoded = bytearray(base64.b64decode(bad["observations"][0]["shape"]))
    encoded[0] = 63
    bad["observations"][0]["shape"] = base64.b64encode(encoded).decode()
    rejection(lambda row: check_native(row, seed), bad)
    original = next(row for row in records if row["name"] == "ones")
    bad = deepcopy(original)
    bad["runs"][0]["trace"][0]["state"] = [0, 63]
    rejection(check_runs, bad)
    bad = deepcopy(original)
    bad["runs"][0]["trace"][0]["grid_values"] += 1
    rejection(check_runs, bad)
    bad = deepcopy(original)
    bad["policies"][0]["selected"] = [FORMATS[0], 1000000]
    rejection(check_policies, bad)
    oracle_rows = [dict(source=[[x.numerator, x.denominator] for x in values],
                        epsilon=[epsilon.numerator, epsilon.denominator],
                        safe_bits=[hex(sum(int(flag) << i for i, flag in enumerate(flags)))
                                   for flags in answers])
                   for (values, epsilon), answers in ORACLE_ROWS.items()]
    (args.directory / "oracle.json").write_text(json.dumps(dict(
        formats=FORMATS, scale_min=-170, scale_max=160,
        bit_index="actual scale minus scale_min", rows=oracle_rows), separators=(",", ":")) + "\n")
    result = dict(status="passed", seed_dependent_singletons=native_count,
        independently_checked_fixtures=len(records), prefix_records=prefixes, joins=len(merged),
        independent_oracle_sources=len(oracle_rows),
        enabled_precision_checks=enabled, equal_refusal_complete_checks=complete,
        naive_core_failures=naive_failures,
        corruption_rejections=["seed_binding", "canonical_state", "stream_state", "work_ledger", "policy_witness"],
        scope="finite numerical/reference-work correctness only; no native, energy or task quality")
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
