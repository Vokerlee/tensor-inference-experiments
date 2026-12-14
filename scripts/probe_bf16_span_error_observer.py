"""Record the frozen bounded-observer corpus and explicitly paid exact replays.

Run only in the bounded hosted gate. Compact arrays retain every state field;
their column names are recorded in provenance, not inferred by the reader.
"""

import argparse
from bisect import bisect_left
from dataclasses import asdict
from enum import Enum
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback

from bf16_span_error_observer import Configuration, SpanErrorObserver
from fp8_squared_budget_triage import SourceSummary


CONFIGURATIONS = ((4, 13, 256, 64), (3, 28, 256, 128), (4, 0, 2, 32))
BUDGETS = (None, 0, 10, 12, 32)
WORK_COLUMNS = (
    "decoded_words", "normalized_nonzero", "source_squares", "residual_squares",
    "intrinsic_roundings", "source_alignment_shifts", "anchor_realign_shifts",
    "source_counter_additions", "merges", "merge_alignment_shifts", "merge_counter_additions",
)
STATE_COLUMNS = ("count", "maximum_word", "minimum_exponent", "energy", "intrinsic_error", "fallback", "work")
FROZEN_PATHS = (
    "scripts/bf16_span_error_observer.py", "scripts/probe_bf16_span_error_observer.py",
    "scripts/audit_bf16_span_error_observer.py", ".github/workflows/bf16-span-error-observer.yml",
    "scripts/fp8_squared_budget_triage.py", "scripts/audit_fp8_squared_budget_triage.py",
)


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


def compact(observer):
    state = observer.state()
    return [state.count, state.maximum_word, state.minimum_exponent, state.energy,
            state.intrinsic_error, list(state.fallback), [state.work[key] for key in WORK_COLUMNS]]


def build(words, configuration):
    observer = SpanErrorObserver(configuration)
    for word in words:
        observer.observe(word)
    return observer


def sources():
    for length in range(6):
        for index, words in enumerate(product((0, 0x3F80, 0x3F88, 0x3880), repeat=length)):
            yield f"exhaustive/{length}/{index}", list(words)
    core = [0x3F88] + [0x3F80] * 2 + [0x3F00] * 3 + [0x3E80] + [0x3E00] * 3 + [0x3D80] * 3
    boundary = core + [0x3680]
    groups = [("core13", core), ("boundary14", boundary),
              ("boundary128", boundary + [0] * 114), ("boundary256", boundary + [0] * 242)]
    for count in (128, 256):
        groups.append((f"one_zeros_{count}", [0x3F80] + [0] * (count - 1)))
    for depth in (13, 14, 28, 29):
        descending = [(127 - exponent) << 7 for exponent in range(depth + 1)]
        groups += [(f"descending_{depth}", descending), (f"ascending_{depth}", descending[::-1])]
        for maximum in (0x3FE0, 0x3FF0):
            for tail in (0, 16):
                words = [maximum, ((127 - depth) << 7) + tail]
                label = f"max_{maximum:04x}_depth_{depth}_tail_{tail}"
                groups += [(label, words), (label + "_signed", [words[0] | 32768, words[1]])]
    for word in (1, 127, 128, 0x7F7F):
        groups += [(f"extreme_{word:04x}", [0, word, 0]),
                   (f"extreme_{word:04x}_signed", [0x8000, word | 32768, 0])]
    groups.append(("mixed_extremes", [0, 1, 127, 128, 0x7F7F, 0x8000]))
    for maximum in (2, 256):
        for count in (maximum, maximum + 1):
            groups.append((f"ones_{count}_limit_{maximum}", [0x3F80] * count))
    for identifier, words in groups:
        yield identifier, words
        yield identifier + "/reverse", words[::-1]


@lru_cache(maxsize=256)
def scaled_entries(name, scale):
    mantissa, bias = (3, 7) if name == "E4M3FN" else (2, 15)
    result = []
    for word in range(127 if name == "E4M3FN" else 124):
        exponent, fraction = divmod(word, 1 << mantissa)
        significand = fraction if exponent == 0 else (1 << mantissa) + fraction
        value = significand * Fraction(2) ** ((1 if exponent == 0 else exponent) - bias - mantissa + scale)
        result.append((value, word))
    return tuple(result)


@lru_cache(maxsize=32768)
def cast_word(word, name, scale):
    exponent, fraction = divmod(word & 32767, 128)
    value = (fraction if exponent == 0 else 128 + fraction) * Fraction(2) ** ((1 if exponent == 0 else exponent) - 134)
    table = scaled_entries(name, scale)
    position = bisect_left([item[0] for item in table], value)
    candidates = range(max(0, position - 1), min(len(table), position + 1))
    selected = min(candidates, key=lambda index: (abs(value - table[index][0]), table[index][1] % 2))
    return table[selected][1] | (128 if word & 32768 else 0), (value - table[selected][0]) ** 2


def exact_replay(words, name, scale):
    casts = [cast_word(word, name, scale) for word in words]
    return [item[0] for item in casts], sum((item[1] for item in casts), Fraction(0))


def make_row(identifier, words, index):
    configuration = Configuration(*CONFIGURATIONS[index])
    observer = SpanErrorObserver(configuration)
    prefixes = [compact(observer)]
    baseline = SourceSummary(configuration.precision)
    for word in words:
        observer.observe(word)
        baseline.observe(word)
        prefixes.append(compact(observer))
    middle = len(words) // 2
    left, right = build(words[:middle], configuration), build(words[middle:], configuration)
    empty = SpanErrorObserver(configuration)
    merges = {"midpoint": left.merge(right), "reversed": right.merge(left),
              "empty_left": empty.merge(observer), "empty_right": observer.merge(empty)}
    name = "E4M3FN" if configuration.precision == 4 else "E5M2"
    least = observer.least_covering_exponent(name)
    queries = []
    for scale in range(least - 1, least + 3):
        decisions, controls, actual, providers = [], [], [], []
        error, casts = None, []
        for shift in BUDGETS:
            answer = observer.query(name, scale, shift)
            rho = Fraction(0) if shift is None else Fraction(1, 1 << (shift // 2))
            control = baseline.decide(name, rho, scale)
            if answer.verdict != "uncovered" and error is None:
                casts, error = exact_replay(words, name, scale)
            decisions.append([answer.verdict, answer.reason])
            controls.append([control.verdict.value, control.lower_error, control.upper_error, control.budget])
            actual.append(None if error is None else error <= control.budget)
            provider = None
            if answer.verdict in ("refine", "fallback"):
                replay_words, replay_error = exact_replay(words, name, scale)
                provider = [len(words), len(words), replay_error, replay_words]
            providers.append(provider)
        queries.append(dict(scale=scale, answers=decisions, baseline=controls, actual=actual,
                            error=error, reconstruction_words=casts, providers=providers,
                            evidence_casts=len(words) if error is not None else 0))
    return dict(id=identifier, words=words, configuration=index, format=name, least_scale=least,
                prefixes=prefixes, merges={key: compact(value) for key, value in merges.items()},
                baseline_summary=asdict(baseline.record()), queries=queries, query_state_after=compact(observer))


def invalid_controls():
    results = []
    for index, spec in enumerate(CONFIGURATIONS):
        observer = build([0x3F88], Configuration(*spec))
        name = "E4M3FN" if spec[0] == 4 else "E5M2"
        other = "E5M2" if spec[0] == 4 else "E4M3FN"
        operations = [(f"word:{value!r}", lambda value=value: observer.observe(value))
                      for value in (-1, 65536, True, 1.0, 32640, 32705)]
        operations += [("format:unknown", lambda: observer.query("unknown", 0, 0)),
                       ("format:precision", lambda: observer.query(other, 0, 0)),
                       ("merge:type", lambda: observer.merge(None)),
                       ("merge:configuration", lambda: observer.merge(SpanErrorObserver(Configuration(4, 1, 2, 32)))),
                       ("constructor:type", lambda: SpanErrorObserver(None))]
        for label, values, constructor in (
            ("scale", (-161, 161, True, 0.5), lambda value: observer.query(name, value, 0)),
            ("budget", (-1, 33, True, 0.5), lambda value: observer.query(name, 0, value)),
        ):
            operations += [(f"{label}:{value!r}", lambda value=value, constructor=constructor: constructor(value)) for value in values]
        for label, arguments in (
            ("p2", (2, 0, 2, 32)), ("pbool", (True, 0, 2, 32)),
            ("Dlow", (4, -1, 2, 32)), ("Dhigh", (4, 29, 2, 128)), ("Dbool", (4, True, 2, 32)),
            ("Nlow", (4, 0, 0, 32)), ("Nhigh", (4, 0, 257, 32)), ("Nbool", (4, 0, True, 32)),
            ("bits", (4, 0, 2, 16)), ("bitsbool", (4, 0, 2, True)), ("width", (4, 13, 256, 32)),
        ):
            operations.append((f"config:{label}", lambda arguments=arguments: Configuration(*arguments)))
        for label, operation in operations:
            before, exception = compact(observer), None
            try:
                operation()
            except Exception as error:
                exception = type(error).__name__
            results.append(dict(configuration=index, operation=label, exception=exception,
                                before=before, after=compact(observer)))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(
        protocol_sha256=args.protocol_sha256, schema="bounded-source-observer-v1",
        configurations=CONFIGURATIONS, budget_shifts=BUDGETS,
        state_columns=STATE_COLUMNS, work_columns=WORK_COLUMNS,
        answer_columns=("verdict", "reason"), baseline_columns=("verdict", "lower_error", "upper_error", "budget"),
        provider_columns=("source_reads", "codebook_casts", "error", "reconstruction_words"),
        source_hashes={path: sha256(Path(path).read_bytes()).hexdigest() for path in FROZEN_PATHS},
        limitations="Finite reference gate; no target timing, energy, neural accuracy or novelty claim."))
    try:
        rows = 0
        with (args.output / "records.jsonl").open("w") as stream:
            for identifier, words in sources():
                for index in range(len(CONFIGURATIONS)):
                    stream.write(json.dumps(encoded(make_row(identifier, words, index)), separators=(",", ":")) + "\n")
                    rows += 1
        invalid = invalid_controls()
        save(args.output / "invalid.json", invalid)
        save(args.output / "producer.json", dict(status="recorded", rows=rows, invalid=len(invalid)))
        print(json.dumps(dict(status="recorded", rows=rows, invalid=len(invalid))))
    except Exception:
        save(args.output / "producer-failure.json", dict(status="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
