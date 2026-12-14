"""Preserve the frozen FP8 triage corpus, including complete casts and fallback.

Source-summary work, evidence-oracle work and an actually replayed refinement
provider are separate ledgers. None is target timing or energy.
"""

import argparse
from bisect import bisect_left
from dataclasses import asdict
from enum import Enum
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import traceback

from fp8_squared_budget_triage import SourceSummary, Verdict


FORMATS = {"E4M3FN": (4, 3, 7), "E5M2": (3, 2, 15)}
TOLERANCES = (Fraction(0), Fraction(1, 64), Fraction(1, 32), Fraction(1, 16))


def encoded(value):
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: encoded(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encoded(item) for item in value]
    return value


def save(path, value):
    path.write_text(json.dumps(encoded(value), sort_keys=True, separators=(",", ":")) + "\n")


def power(exponent):
    return Fraction(2) ** exponent


def bf16_value(word):
    exponent, tail = (word >> 7) & 255, word & 127
    value = tail * power(-133) if not exponent else (128 + tail) * power(exponent - 134)
    return -value if word & 32768 else value


@lru_cache(maxsize=2)
def codebook(name):
    _, mantissa, bias = FORMATS[name]
    entries = []
    for word in range(128):
        if (name == "E4M3FN" and word == 127) or (name == "E5M2" and word >= 124):
            continue
        exponent, tail = word >> mantissa, word & ((1 << mantissa) - 1)
        value = (tail if exponent == 0 else (1 << mantissa) + tail)
        value *= power((1 if exponent == 0 else exponent) - bias - mantissa)
        entries.append((value, word))
    return tuple(entries)


def cast_source(words, name, scale):
    entries = codebook(name)
    values = [value * power(scale) for value, _ in entries]
    result, total = [], Fraction(0)
    for source in words:
        value = bf16_value(source)
        magnitude = abs(value)
        position = bisect_left(values, magnitude)
        candidates = range(max(0, position - 1), min(len(values), position + 1))
        best = min(candidates, key=lambda index: (abs(values[index] - magnitude), entries[index][1] & 1))
        output = entries[best][1] | (128 if source & 32768 else 0)
        result.append(output)
        total += (magnitude - values[best]) ** 2
    return result, total


def summarize(words, precision):
    summary = SourceSummary(precision)
    for word in words:
        summary.observe(word)
    return summary


def named_groups():
    core = [0x3F88] + [0x3F80] * 2 + [0x3F00] * 3 + [0x3E80] + [0x3E00] * 3 + [0x3D80] * 3
    boundary = core + [0x3680]
    left, right, tail = [0x4000, 0x3F52, 0x3F8C], [0x4000, 0, 0x3FAF], [0x3F88] * 2
    groups = [
        ("core13", core), ("boundary14", boundary),
        ("boundary128", boundary + [0] * (128 - len(boundary))),
        ("boundary256", boundary + [0] * (256 - len(boundary))),
        ("credit_left", left), ("credit_right", right),
        ("credit_left_appended", left + tail), ("credit_right_appended", right + tail),
    ]
    extremes = [0x0001, 0x007F, 0x0080, 0x7F7F]
    for word in extremes + [word | 0x8000 for word in extremes]:
        groups.append((f"single_{word:04x}", [word]))
    groups.append(("mixed_extremes", extremes + [word | 0x8000 for word in extremes] + [0]))
    for length in (128, 256):
        groups.append((f"signed_alternating_{length}", [0xBF80, 0x3F88] * (length // 2)))
        groups.append((f"opposite_alternating_{length}", [0x3F80, 0xBF88] * (length // 2)))
        groups.append((f"zeros_{length}", [0] * length))
    return groups


def queries(summary, words, name, scales):
    result = []
    for scale in scales:
        for tolerance in TOLERANCES:
            decision = summary.decide(name, tolerance, scale)
            covered = decision.verdict != Verdict.UNCOVERED
            casts, error = cast_source(words, name, scale) if covered else ([], None)
            actual = None if error is None else error <= decision.budget
            refinement = None
            if decision.verdict == Verdict.REFINE:
                replay_casts, replay_error = cast_source(words, name, scale)
                refinement = dict(source_reads=len(words), codebook_casts=len(words),
                                  words=replay_casts, error=replay_error,
                                  admitted=replay_error <= decision.budget)
            result.append(dict(scale=scale, tolerance=tolerance, decision=asdict(decision),
                               reconstruction_words=casts, error=error, actual_admission=actual,
                               evidence_oracle_casts=len(words) if covered else 0,
                               refinement_provider=refinement))
    return result


def row(identifier, words, name, named):
    precision = FORMATS[name][0]
    summary = summarize(words, precision)
    least = summary.least_covering_exponent(name)
    scales = [least - 1, least, least + 1] if named else ([least, least + 1] if any(words) else [0])
    middle = len(words) // 2
    left, right = summarize(words[:middle], precision), summarize(words[middle:], precision)
    empty = SourceSummary(precision)
    merges = {"midpoint": left.merge(right), "reversed": right.merge(left),
              "empty_left": empty.merge(summary), "empty_right": summary.merge(empty)}
    return dict(id=identifier, words=words, format=name, least_scale=least,
                summary=asdict(summary.record()),
                merges={key: asdict(value.record()) for key, value in merges.items()},
                queries=queries(summary, words, name, scales))


def invalid_controls():
    results = []
    for precision, name in ((4, "E4M3FN"), (3, "E5M2")):
        summary = summarize([0x3F88], precision)
        operations = []
        for value in (-1, 65536, True, 0x7F80, 0x7FC1):
            operations.append((f"word:{value!r}", lambda value=value: summary.observe(value)))
        operations.extend([
            ("precision:2", lambda: SourceSummary(2)),
            ("precision:bool", lambda: SourceSummary(True)),
            ("merge:precision", lambda: summary.merge(SourceSummary(7 - precision))),
            ("merge:type", lambda: summary.merge(object())),
            ("tolerance:negative", lambda: summary.decide(name, Fraction(-1, 32), 0)),
            ("tolerance:float", lambda: summary.decide(name, 0.5, 0)),
            ("tolerance:bool", lambda: summary.decide(name, True, 0)),
            ("scale:bool", lambda: summary.decide(name, Fraction(1, 32), True)),
            ("scale:float", lambda: summary.decide(name, Fraction(1, 32), 0.0)),
            ("scale:high", lambda: summary.decide(name, Fraction(1, 32), 161)),
            ("scale:low", lambda: summary.decide(name, Fraction(1, 32), -161)),
            ("format:unknown", lambda: summary.decide("other", Fraction(1, 32), 0)),
            ("format:precision", lambda: summary.decide("E5M2" if precision == 4 else "E4M3FN", 0, 0)),
        ])
        for label, operation in operations:
            before = asdict(summary.record())
            try:
                operation()
            except ValueError as error:
                exception = type(error).__name__
            else:
                raise AssertionError(f"Invalid operation accepted: {name}/{label}")
            after = asdict(summary.record())
            assert before == after
            results.append(dict(format=name, operation=label, exception=exception, before=before, after=after))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(protocol_sha256=args.protocol_sha256,
                                             source_contract="finite BF16 / decoded FP8 values; no clipping"))
    counts = dict(exhaustive_sources=0, named_sources=0, rows=0, queries=0,
                  verdicts={value.value: 0 for value in Verdict}, refinement_reads=0,
                  intrinsic_projections=0, scaled_evidence_casts=0)
    try:
        with (args.output / "records.jsonl").open("w") as output:
            def emit(identifier, words, named):
                counts["named_sources" if named else "exhaustive_sources"] += 1
                for name in FORMATS:
                    record = row(identifier, words, name, named)
                    output.write(json.dumps(encoded(record), sort_keys=True, separators=(",", ":")) + "\n")
                    output.flush()
                    counts["rows"] += 1
                    counts["queries"] += len(record["queries"])
                    counts["intrinsic_projections"] += record["summary"]["work"]["intrinsic_projections"]
                    for query in record["queries"]:
                        counts["verdicts"][query["decision"]["verdict"].value] += 1
                        counts["scaled_evidence_casts"] += query["evidence_oracle_casts"]
                        if query["refinement_provider"]:
                            counts["refinement_reads"] += query["refinement_provider"]["source_reads"]
            for length in range(6):
                for index, words in enumerate(product((0, 0x3F80, 0x3F88), repeat=length)):
                    emit(f"exhaustive/{length}/{index}", list(words), False)
            for identifier, words in named_groups():
                emit(identifier, words, True)
        save(args.output / "invalid.json", invalid_controls())
        save(args.output / "summary.json", dict(complete=True, **counts))
    except BaseException:
        save(args.output / "producer-failure.json", dict(complete=False, counts=counts, traceback=traceback.format_exc()))
        raise
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
