"""Preserve count encodings, native word certificates and all adverse controls."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import traceback

from filter_fraction_reference import Format, power
from filter_interval_observer import ConstructionLimit, QueryBudget
from filter_word_certificate import WordCertificate, count_sources as encode_sources, counted_step, rational_preimage
from guard_word_paths import dwell_graph, hamming_bounds


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROUNDING_REQUESTS = 0
SOURCE_FILES = (
    "scripts/filter_word_certificate.py", "scripts/guard_word_paths.py",
    "scripts/probe_count_guard_words.py", "scripts/audit_count_guard_words.py",
    "scripts/audit_filter_words.py",
    "scripts/ratio_native_reference.py", "scripts/filter_fraction_reference.py",
    "scripts/filter_interval_observer.py", "scripts/audit_binary_filter_observer.py",
    "scripts/research_log_capsule.py", "tests/test_count_guard_words.py",
    ".github/workflows/count-guard-words.yml",
)


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def count_sources(native, count, encoder="division"):
    global SOURCE_ROUNDING_REQUESTS
    SOURCE_ROUNDING_REQUESTS += count + 1 + int(encoder == "reciprocal")
    return encode_sources(native, count, encoder)


def ceiling(value):
    return -((-value.numerator) // value.denominator)


def source_block(count, budget):
    source = Format(8, 127)
    words = count_sources(source, count)
    rows = []
    for index, word in enumerate(words):
        observation = source.value(word)
        row = [index, word]
        for precision in (8, 24):
            native = Format(precision, 127)
            lower = native.rounded(Fraction(1, 8))
            actual = counted_step(native, lower, 0, observation, 3, budget)
            a, b, closed = rational_preimage(precision, 8, 3)
            value = Fraction(index, count)
            expected = a <= value and (value <= b if closed else value < b)
            if (actual[0] == native.rounded(Fraction(1, 2))) != expected:
                raise ValueError("Direct count preimage formula disagrees with native rounding")
            row.extend([*actual, int(expected)])
        rows.append(row)
    bounds = []
    for precision in (8, 24):
        a, b, closed = rational_preimage(precision, 8, 3)
        first = max(0, ceiling(count * a))
        last = min(count, (count * b).numerator // (count * b).denominator if closed else ceiling(count * b) - 1)
        bounds.append([precision, first, last, first <= last])
    return dict(count=count, rows=rows, integer_bounds=bounds)


def prove_word(name, precision, bias, source_precision, source_bias, count, modes,
               budget, encoder="division", initial=(0, 0)):
    source = Format(source_precision, source_bias)
    source_words = count_sources(source, count, encoder)
    alphabet = [source.value(word) for word in source_words]
    builder = WordCertificate(precision, bias, 3, alphabet, budget=budget)
    record = dict(name=name, precision=precision, bias=bias, lower_power=3,
                  source_precision=source_precision, source_bias=source_bias,
                  count=count, encoder=encoder, source_words=source_words,
                  modes=list(modes), initial=list(initial))
    try:
        record.update(builder.construct(modes, initial))
    except ConstructionLimit as error:
        record.update(builder.partial(str(error)))
    return record


def small_graph(precision, bias, count, budget):
    source = Format(3, 6)
    source_words = count_sources(source, count)
    alphabet = sorted({source.value(word) for word in source_words})
    native = Format(precision, bias)
    lower, upper = native.rounded(Fraction(1, 8)), native.rounded(Fraction(1, 2))
    rows = []
    for word in range(native.unit + 1):
        for mode in (0, 1):
            if (word < upper if mode == 0 else word > lower):
                rows.append([word, mode, *[list(counted_step(native, word, mode, value, 3, budget))
                                          for value in alphabet]])
    return dict(precision=precision, bias=bias, source_precision=3, source_bias=6,
                count=count, alphabet=[str(value) for value in alphabet], rows=rows)


def forward_control(precision, count, encoder, initial_value, initial_mode, counts, budget):
    source, native = Format(8, 127), Format(precision, 127)
    words = count_sources(source, count, encoder)
    state = native.rounded(initial_value), initial_mode
    path = [list(state)]
    for index in counts:
        state = counted_step(native, *state, source.value(words[index]), 3, budget)
        path.append(list(state))
    return dict(precision=precision, bias=127, source_precision=8, source_bias=127,
                count=count, encoder=encoder, counts=counts,
                initial=path[0], source_words=words, path=path)


def canonical_generator(precision, lower_power, budget):
    source, native = Format(8, 127), Format(precision, 127)
    lower = power(-lower_power)
    states = [[native.rounded(Fraction(0)), 0], [native.rounded(lower), 0]]
    states.extend([native.rounded(power(-age)), 1] for age in range(1, lower_power))
    recipes = [(0, 0, 0, 0), (0, 1, 1, 2), (1, 0, lower, 1), (1, 1, 1 - lower, 2)]
    recipes.extend((age + 1, 1, 0, age + 2) for age in range(1, lower_power - 1))
    recipes.extend([(lower_power, 1, 2 * lower, lower_power), (lower_power, 0, 0, 1)])
    source_alphabet = set(count_sources(source, 256))
    rows = []
    for start, mode, observation, target in recipes:
        encoded = source.rounded(Fraction(observation))
        if encoded not in source_alphabet:
            raise ValueError("Canonical source is absent from the valid count alphabet")
        actual = counted_step(native, *states[start], source.value(encoded), lower_power, budget)
        if list(actual) != states[target] or actual[1] != mode:
            raise ValueError("Canonical source did not realize its declared edge")
        rows.append([start, mode, encoded, target, *actual])
    return dict(precision=precision, bias=127, lower_power=lower_power,
                states=states, edges=rows, recognizer=dwell_graph(lower_power))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    if len(args.protocol_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.protocol_sha256):
        raise ValueError("A frozen protocol SHA256 is required")
    destination = args.output.resolve()
    if destination.parent != ROOT / "results" or destination.exists():
        raise ValueError("A fresh direct results child is required")
    destination.mkdir(parents=True)
    source = dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
                  protocol_sha256=args.protocol_sha256,
                  source_files={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES})
    write_json(destination / "sources.json", source)
    grid, words, graphs = [], [], []
    controls = dict(encoders=[], forwards=[], canonical=[], diagnostics=[], tie_letters=[])
    budget = QueryBudget()

    def save():
        write_json(destination / "count-grid.json", grid)
        write_json(destination / "words.json", words)
        write_json(destination / "small-graphs.json", graphs)
        controls["total_native_queries"] = budget.used
        controls["count_encoder_rounding_requests"] = SOURCE_ROUNDING_REQUESTS
        write_json(destination / "controls.json", controls)

    save()
    try:
        for count in range(1, 257):
            grid.append(source_block(count, budget))
        save()
        target = [1, 1, 0, 1, 1, 0]
        for precision in (8, 24):
            for count in (9, 25):
                words.append(prove_word(f"p{precision}-n{count}-division", precision, 127,
                                        8, 127, count, target, budget))
                save()
        words.append(prove_word("p8-n25-reciprocal", 8, 127, 8, 127, 25, target, budget, "reciprocal"))
        save()
        for precision, bias, count in ((3, 6, 1), (4, 7, 3)):
            graphs.append(small_graph(precision, bias, count, budget))
            for modes in product((0, 1), repeat=6):
                words.append(prove_word(f"small-p{precision}-" + "".join(map(str, modes)),
                                        precision, bias, 3, 6, count, modes, budget))
            save()
        source_native = Format(8, 127)
        for count in (25, 128, 256):
            direct = count_sources(source_native, count)
            reciprocal = count_sources(source_native, count, "reciprocal")
            controls["encoders"].append(dict(count=count, division=direct, reciprocal=reciprocal))
            if count != 25 and direct != reciprocal:
                raise ValueError("POT count encoders disagree")
        for precision, encoder in ((8, "division"), (24, "division"), (8, "reciprocal")):
            controls["forwards"].append(forward_control(precision, 25, encoder, Fraction(0), 0,
                                                        [25, 0, 0, 22, 0, 0], budget))
        for precision in (8, 24):
            controls["forwards"].append(forward_control(precision, 9, "division", Fraction(7, 16), 1,
                                                        [0, 0, 8, 0, 0], budget))
            for lower_power in range(3, 9):
                controls["canonical"].append(canonical_generator(precision, lower_power, budget))
        for index in (447, 449, 451):
            encoded = source_native.rounded(Fraction(index, 512))
            results = []
            for precision in (8, 24):
                native = Format(precision, 127)
                results.append(list(counted_step(native, native.rounded(Fraction(1, 8)), 0,
                                                 source_native.value(encoded), 3, budget)))
            controls["tie_letters"].append([index, 512, encoded, *results])
        controls["diagnostics"] = [hamming_bounds(target), hamming_bounds(target, forbidden=[0, *target])]
        controls["conditional_work"] = dict(prefix=target[:5], matrix=[1, 128, 256], issues=[1, 2],
                                             metric_kind="ideal row/panel work; not cycles/energy")
        save()
        print(json.dumps(dict(status="complete" if all(word["status"] == "complete" for word in words) else "inconclusive",
                              count_domains=len(grid), word_certificates=len(words), small_graphs=len(graphs),
                              canonical=len(controls["canonical"]), native_queries=budget.used)), flush=True)
    except ConstructionLimit as error:
        controls["status"] = "inconclusive"
        controls["reason"] = str(error)
        save()
        print(json.dumps(dict(status="inconclusive", reason=str(error))), flush=True)
    except Exception:
        save()
        write_json(destination / "first-failure.json", dict(traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
