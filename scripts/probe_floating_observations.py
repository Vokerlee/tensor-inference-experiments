"""Preserve complete bounded evidence for query-specific representation observers."""

import argparse
import base64
from dataclasses import asdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import struct
import subprocess

from directed_packing import from_bf16
from floating_observations import (BOOKS, E4, E5, I4, covering, merge_fixed,
    merge_late, observe, observe_late, power, precision_error, representation_error)
from numerical_packet_values import Mode, eligible, evaluate

ROOT = Path(__file__).resolve().parents[1]
FILES = ["scripts/floating_observations.py", "scripts/numerical_packet_values.py",
    "scripts/probe_floating_observations.py", "scripts/audit_floating_observations.py",
    "tests/test_floating_observations.py", ".github/workflows/floating-observations.yml",
    "scripts/directed_packing.py", "scripts/research_log_capsule.py"]
TOLERANCES = (power(-26), F(3, 8))


def encoded(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: encoded(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encoded(item) for item in value]
    return value


def save(path, value):
    path.write_text(json.dumps(encoded(value), separators=(",", ":")) + "\n")


def packed(values, code):
    return base64.b64encode(struct.pack("<" + code * len(values), *values)).decode()


def classes():
    rows = []
    for book in (E4, E5):
        for exponent in range(book.quantum - 9, book.maximum.bit_length() - 5):
            for mantissa in range(128, 256):
                for sign in (-1, 1):
                    value = sign * mantissa * power(exponent)
                    rows.append([book.name, sign * mantissa, exponent,
                                 representation_error(value, book, 0)])
        rows.append([book.name, 0, 0, F(0)])
    return rows


def fixed_sources():
    words = [w for w in range(65536) if (w & 0x7FFF) < 0x7F80]
    records = []
    for epsilon in TOLERANCES:
        failures, precisions = [], []
        for word in words:
            observation = observe((F(from_bf16(word)),), epsilon)
            failures.append(32767 if observation.failure is None else observation.failure)
            precisions.append(observation.required_precision)
        records.append(dict(epsilon=epsilon, failures=packed(failures, "h"),
                            precisions=packed(precisions, "B")))
    return dict(words=packed(words, "H"), observations=records)


def blocks():
    sources = [(F(0),), (F(1), power(-25)), (F(1), F(9, 8)),
        (power(-25), F(9, 8)), (-F(1), -power(-25)), (-F(1), -F(9, 8)),
        (-power(-25), -F(9, 8)), (F(225, 32), F(1, 2)),
        (F(225, 32), F(3, 4)),
        (power(-133), 127 * power(-133), power(-126), 255 * power(120))]
    records = []
    for values in sources:
        half = len(values) // 2
        late = observe_late(values)
        fixed, queries = [], []
        for epsilon in TOLERANCES:
            whole = observe(values, epsilon)
            merged = merge_fixed(observe(values[:half], epsilon),
                                 observe(values[half:], epsilon))
            fixed.append(dict(state=asdict(whole), merged=asdict(merged),
                              idempotent=asdict(merge_fixed(whole, whole))))
        for book in BOOKS:
            for shift in range(-2, 3):
                scale = covering(late.maximum, book) + shift
                actual = max(representation_error(x, book, scale) for x in values)
                queries.append(dict(book=book.name, scale=scale, error=actual,
                    late=late.error(book, scale),
                    fixed=[observe(values, e).safe(book, scale) for e in TOLERANCES]))
        restrictions = []
        for mask in range(1, 1 << len(values)):
            child = tuple(x for i, x in enumerate(values) if mask & (1 << i))
            for book in BOOKS:
                parent_scale = covering(late.maximum, book)
                child_scale = covering(max(map(abs, child)), book)
                restrictions.append([mask, book.name, child_scale,
                    max(representation_error(x, book, child_scale) for x in child),
                    parent_scale,
                    max(representation_error(x, book, parent_scale) for x in values)])
        records.append(dict(source=values, fixed=fixed, late=asdict(late),
            restrictions=restrictions,
            merged_late=asdict(merge_late(observe_late(values[:half]),
                                        observe_late(values[half:]))), queries=queries))
    collision = []
    for values in sources[7:9]:
        short = observe_late(values, (I4,))
        try:
            short.error(I4, 0)
            refused = False
        except ValueError:
            refused = True
        collision.append(dict(source=values, covered=asdict(short),
            precision3=max(precision_error(x, 3) for x in values), refused=refused,
            guarded_error=observe_late(values, (I4,), fine_guard=True).error(I4, 0)))
    return dict(blocks=records, missing_query_collision=collision)


def packets():
    alphabet = dict(A=power(-25), B=F(9, 8), C=F(1), D=F(0))
    labels = {key: observe((value,), TOLERANCES[0]) for key, value in alphabet.items()}
    modes = (Mode(E4, 2, 1), Mode(E5, 2, 1))
    weighted = (Mode(E4, 4, 3), Mode(E5, 3, 2))
    words = ["".join(w) for n in range(1, 6) for w in product(alphabet, repeat=n)]
    words += ["ABBAAB", "DDDDDD"]
    rows = []
    for word in words:
        observations = tuple(labels[key] for key in word)
        previous, total = 1, 1
        for i in range(1, len(word)):
            pair_ok = any(eligible(observations[i-1:i+1], mode) for mode in modes)
            previous = 1 - previous if pair_ok else 1
            total += previous
        fixed = 0
        for start in range(0, len(word), 2):
            group = observations[start:start + 2]
            fixed += 1 if any(eligible(group, mode) for mode in modes) else len(group)
        rows.append(dict(word=word, unit_issue=evaluate(observations, modes),
            weighted=evaluate(observations, weighted), one_bit_cost=total,
            fixed_pair_cost=fixed))
    return dict(alphabet=alphabet, logical_multiplicity=128, epsilon=TOLERANCES[0],
        unit_modes=[[m.book.name, m.capacity, m.price] for m in modes],
        weighted_modes=[[m.book.name, m.capacity, m.price] for m in weighted], rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    data = {"classes.json": classes(), "fixed.json": fixed_sources(),
            "blocks.json": blocks(), "packets.json": packets()}
    for name, records in data.items():
        save(output / name, records)
    report = dict(source_revision=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        python=platform.python_version(),
        source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
        reduced_classes=len(data["classes.json"]), finite_bf16_words=65280,
        fixed_tolerances=TOLERANCES, source_observations=130560,
        blocks=len(data["blocks.json"]["blocks"]), packet_words=len(data["packets.json"]["rows"]),
        not_claimed=["new generic theory or established novelty", "native cast or GEMM conformance",
            "hardware time or energy", "NN task quality or prevalence", "causal optimal emitter",
            "independent aliases", "all tolerances enumerated", "infinite scales enumerated"])
    save(output / "report.json", report)
    print(json.dumps(encoded(report)), flush=True)


if __name__ == "__main__":
    main()
