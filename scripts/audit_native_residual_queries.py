"""Independent exact-source audit; never imports the candidate or producer.

Canonical values are found by interval/grid enumeration, native results by
decoded exact distances and codebook membership. Finite checks are not a proof
over the reals, and are not measurements of target service or energy.
"""

import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import traceback

from audit_floating_observations import binary, source
from audit_safe_retargeting import fp8, raw_words


ROOT = Path(__file__).resolve().parents[1]
NAMES = ("e4m3fn", "e5m2")
SOURCES = {
    "scripts/native_residual_queries.py", "scripts/probe_native_residual_queries.py",
    "scripts/audit_native_residual_queries.py", "scripts/scalar_witnesses.py",
    "scripts/safe_retargeting.py", "scripts/floating_observations.py",
    "scripts/audit_safe_retargeting.py", "scripts/audit_floating_observations.py",
    "scripts/research_log_capsule.py", ".github/workflows/native-residual-queries.yml",
}


def rational(pair):
    assert isinstance(pair, list) and len(pair) == 2
    assert all(type(v) is int for v in pair) and pair[1] > 0
    return F(*pair)


def floor_log2(x):
    assert x > 0
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    return exponent - (binary(exponent) > x)


@lru_cache(maxsize=16384)
def oracle(x, epsilon):
    """Search descending dyadic grids; no parity or XOR witness formula."""
    assert epsilon > 0
    if abs(x) <= epsilon:
        return F(0)
    if x < 0:
        return -oracle(-x, epsilon)
    lower, upper = x - epsilon, x + epsilon
    for exponent in range(floor_log2(upper), floor_log2(epsilon) - 2, -1):
        step = binary(exponent)
        quotient = lower / step
        first = (quotient.numerator + quotient.denominator - 1) // quotient.denominator
        last = upper // step
        if first <= last:
            assert first == last and first % 2 == 1
            return first * step
    raise AssertionError("the bounded interval search missed a dyadic point")


def distance(x, s):
    lower = x // s
    return min(abs(x - lower * s), abs(x - (lower + 1) * s))


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def check_normalized(path):
    expected = ((m, n) for m in range(1, 256, 2) for n in range(m))
    count = 0
    for row, key in zip(records(path), expected, strict=True):
        m, n, value, outputs = row
        assert (m, n) == key and len(outputs) == 10
        epsilon = F(2 * n + 1, 2)
        assert F(value) == oracle(F(m), epsilon)
        for exponent, output in enumerate(outputs):
            period = binary(exponent)
            assert F(output) == distance(F(value), period)
            assert F(output) == oracle(distance(F(m), period), epsilon)
        count += 1
    assert count == 16384
    return count


def check_classification(path):
    ratios = sorted({F(a, b) for a in range(1, 13) for b in range(1, 7)})
    expected = ((a, e, r) for a in (-2, 0, 2) for e in (F(1, 2), F(3, 4)) for r in ratios)
    count, mismatches = 0, 0
    for row, key in zip(records(path), expected, strict=True):
        exponent, eps_pair, period_pair, declared, samples = row
        ratio_epsilon, ratio = rational(eps_pair), rational(period_pair)
        assert (exponent, ratio_epsilon, ratio) == key
        q = binary(exponent)
        s, epsilon = ratio * q, ratio_epsilon * q
        compatible = (ratio.numerator == 1 or ratio.denominator == 1 and ratio.numerator % 2 == 0)
        assert type(declared) is bool and declared == compatible
        required = {q * k / 8 for k in range(-64, 65)}
        if s < q or q < s < 2 * q:
            required.add(q)
        elif s >= 2 * q:
            required.add(((s / (2 * q)).__ceil__()) * q)
            required.add(s + q / 2)
        seen, different = set(), False
        for x_pair, left_pair, right_pair in samples:
            x, left, right = map(rational, (x_pair, left_pair, right_pair))
            assert x not in seen
            seen.add(x)
            assert left == distance(oracle(x, epsilon), s)
            assert right == oracle(distance(x, s), epsilon)
            different |= left != right
            mismatches += left != right
        assert seen == required and different == (not compatible)
        count += 1
    return {"periods": count, "sample_mismatches": mismatches}


def native_keys():
    for index, name in enumerate(NAMES):
        low, high = (-11, 11) if index == 0 else (-18, 18)
        finite = []
        for word in range(256):
            try:
                fp8(word, name)
            except AssertionError:
                continue
            finite.append(word)
        for frame in (-8, 0, 8):
            for exponent in range(low, high + 1):
                for word in finite:
                    yield index, frame, exponent, word


def check_native(path):
    counts, maxima, total = Counter(), Counter(), 0
    for row, key in zip(records(path), native_keys(), strict=True):
        index, frame, relative_period, word, output, branch, shift, coefficient, bits = row
        assert (index, frame, relative_period, word) == key
        name = NAMES[index]
        value, decoded = fp8(word, name), fp8(output, name)
        assert decoded == distance(value, binary(relative_period))
        assert decoded in raw_words(name)
        assert decoded * binary(frame) == distance(value * binary(frame), binary(frame + relative_period))
        precision = 4 if index == 0 else 3
        fraction_bits, bias = precision - 1, 7 if index == 0 else 15
        field = (word & 127) >> fraction_bits
        exponent = (1 if field == 0 else field) - bias - fraction_bits
        mantissa = (word & ((1 << fraction_bits) - 1)) + ((1 << fraction_bits) if field else 0)
        assert shift == relative_period - exponent
        expected_branch = 0 if not mantissa or shift <= 0 else (1 if shift >= precision + 1 else 2)
        assert branch == expected_branch and coefficient * binary(exponent) == decoded
        if branch != 2:
            assert bits == 0
        else:
            remainder = mantissa % (2**shift)
            assert bits == max(remainder.bit_length(), (2**shift - remainder).bit_length())
            assert bits <= precision + 1
        counts[f"{name}:{branch}"] += 1
        maxima[name] = max(maxima[name], bits)
        total += 1
    return {"rows": total, "branches": dict(counts), "body_bits_max": dict(maxima)}


def raw_program(values, nodes):
    output = []
    for node in nodes:
        op = node[0]
        if op == "input":
            value = values[node[1]]
        elif op == "zero":
            value = F(0)
        elif op == "abs":
            value = abs(output[node[1]])
        elif op == "relu":
            value = max(F(0), output[node[1]])
        elif op == "residual":
            value = distance(output[node[1]], binary(node[2]))
        elif op == "min":
            value = min(output[node[1]], output[node[2]])
        elif op == "max":
            value = max(output[node[1]], output[node[2]])
        else:
            raise AssertionError("unsupported raw program")
        output.append(value)
    return output


def expected_program(lift, length):
    # Frozen separately from the producer so a changed period is detectable.
    return [
        ["input", 0], ["input", 1], ["input", length - 1], ["zero"],
        ["abs", 2], ["relu", 2], ["residual", 0, lift],
        ["residual", 1, lift], ["min", 6, 7], ["max", 1, 4],
        ["abs", 8], ["residual", 9, lift - 2], ["min", 10, 11],
        ["max", 12, 3], ["input", 1], ["residual", 14, lift],
        ["min", 15, 13], ["max", 16, 4], ["residual", 17, lift - 1],
    ]


def check_query(row):
    prefix, index, lift = row["id"].split(":")
    index, lift = int(index), int(lift)
    assert prefix == "residual" and index in (0, 1) and lift in (-8, 0, 8)
    base = ([F(9, 8), F(137, 128), F(0), F(1, 8), -F(137, 128)] if index == 0 else
            [F(1), binary(-20), F(0), -binary(-20)])
    values = [v * binary(lift) for v in base]
    epsilon = (F(3, 32) if index == 0 else binary(-25)) * binary(lift)
    assert rational(row["epsilon"]) == epsilon and row["epoch"] == 7
    assert [source(w) for w in row["source_words"]] == values
    assert list(map(rational, row["source_values"])) == values
    assert row["program"] == expected_program(lift, len(values))
    assert len(row["payload"]) == len(values)
    decoded = [fp8(w, row["format"]) * binary(row["scale"]) for w in row["payload"]]
    assert decoded == [oracle(v, epsilon) for v in values]
    raw = raw_program(values, row["program"])
    on_bytes = raw_program(decoded, row["program"])
    observed = [fp8(w, row["format"]) * binary(row["scale"]) for w in row["output"]]
    assert observed == on_bytes == [oracle(v, epsilon) for v in raw]
    assert [v == 0 for v in observed] == [abs(v) <= epsilon for v in raw]
    labels = {"wrong_epsilon", "wrong_source", "wrong_epoch", "add", "multiply", "argmax",
              "future_dependency", "negative_dependency", "coordinate", "noninteger_period", "nonfinite"}
    assert {v["label"] for v in row["rejections"]} == labels
    assert len(row["rejections"]) == len(labels) and all(v["refused"] and v["reason"] for v in row["rejections"])
    ledger = row["ledger"]
    assert ledger["validation_payload_reads"] == len(values)
    assert ledger["coordinate_payload_reads"] == 4
    assert ledger["result_bytes"] == len(row["program"])
    assert ledger["physical_transactions"] is None and ledger["native_time_or_energy"] is None
    operations = Counter(node[0] for node in row["program"])
    for op, count in operations.items():
        assert ledger["operations"][op] == count
    assert sum(ledger["operations"].get("residual_" + b, 0) for b in ("zero", "identity", "fold")) == operations["residual"]
    assert 0 <= ledger["body_bits_max"] <= (5 if row["format"] == NAMES[0] else 4)
    storage = row["storage"]
    for key, expected in (("common_native_payload", len(values)),
                          ("additional_raw_source_if_retained", 2 * len(values)),
                          ("native_payload_only_query_bytes", len(values)),
                          ("raw_payload_only_query_bytes", 2 * len(values))):
        assert storage[key] == expected
    assert storage["encoder_required"] and storage["raw_consumers_must_be_absent"]
    assert storage["physical_transaction_savings"] is None and storage["total_energy_savings"] is None
    assert storage["known_query_summary_control"] and storage["direct_source_control"]


def check_queries(path):
    rows = list(records(path))
    assert [r["id"] for r in rows] == [f"residual:{i}:{b}" for i in (0, 1) for b in (-8, 0, 8)]
    for row in rows:
        check_query(row)
    damages = []
    original = rows[0]
    for label in ("result_word", "period", "binding", "ledger"):
        damaged = deepcopy(original)
        if label == "result_word":
            damaged["output"][-1] = 0 if damaged["output"][-1] else 1
        elif label == "period":
            damaged["program"][6][2] += 1
        elif label == "binding":
            damaged["id"] = "other:0:-8"
        else:
            damaged["storage"]["raw_payload_only_query_bytes"] += 1
        try:
            check_query(damaged)
        except AssertionError:
            damages.append(label)
        else:
            raise AssertionError("an independently damaged record was accepted")
    return {"parents": len(rows), "nodes": sum(len(r["program"]) for r in rows), "damages_rejected": damages}


def check_controls(path):
    rows = list(records(path))
    assert [r["label"] for r in rows] == ["nonpot", "signed", "native_width", "ordinary_rne"]
    assert rational(rows[0]["left"]) == 1 and rational(rows[0]["right"]) == 2
    assert rational(rows[1]["source"]) == F(23, 16)
    assert rational(rows[1]["canonical_signed"]) == F(1, 2)
    assert rational(rows[1]["signed_canonical"]) == -F(1, 2)
    width = rows[2]
    assert rational(width["residual"]) == 70 and not width["native_member"]
    assert rational(width["semantic_left"]) == rational(width["semantic_right"]) == 70
    assert F(70) not in raw_words(NAMES[0])
    ordinary = rows[3]
    assert rational(ordinary["source"]) == F(137, 128)
    assert rational(ordinary["decoded"]) == F(9, 8)
    assert ordinary["within_epsilon"] and abs(F(137, 128) - F(9, 8)) <= F(3, 32)
    assert rational(ordinary["query"]) == F(1, 8) and rational(ordinary["raw_canonical_query"]) == 0
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    destination = parser.parse_args().directory
    try:
        manifest = json.loads((destination / "manifest.json").read_text())
        assert set(manifest["sources"]) == SOURCES
        for name, digest in manifest["sources"].items():
            assert sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
        assert set(manifest["files"]) == {n + ".jsonl" for n in ("normalized", "classification", "native", "queries", "controls")}
        for name, metadata in manifest["files"].items():
            content = (destination / name).read_bytes()
            assert sha256(content).hexdigest() == metadata["sha256"] and len(content) == metadata["bytes"]
        summary = {
            "normalized": check_normalized(destination / "normalized.jsonl"),
            "classification": check_classification(destination / "classification.jsonl"),
            "native": check_native(destination / "native.jsonl"),
            "queries": check_queries(destination / "queries.jsonl"),
            "controls": check_controls(destination / "controls.jsonl"),
        }
        assert manifest["counts"] == {
            "normalized": summary["normalized"], "classification": summary["classification"]["periods"],
            "native": summary["native"]["rows"], "queries": summary["queries"]["parents"],
            "controls": summary["controls"],
        }
        result = {"status": "PASSED", "scope": "Declared finite domains and independent damage controls only",
                  "general_proof_verified": False, "native_gain_measured": False, "summary": summary}
        (destination / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    except BaseException:
        (destination / "first-audit-failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
