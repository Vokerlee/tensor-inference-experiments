"""Bounded complete records for canonical residual/query capabilities.

Run only in the dedicated standard hosted CPU workflow. All records are exact
fractions or raw words. No timing is interpreted as accelerator performance.
"""

import argparse
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import struct
import traceback

from floating_observations import power
from native_residual_queries import QueryParent, canonical, evaluate, residual_word
from safe_retargeting import Refused, _exact_words, decode
from scalar_witnesses import encode


ROOT = Path(__file__).resolve().parents[1]
NAMES = ("e4m3fn", "e5m2")
FILES = (
    "scripts/native_residual_queries.py", "scripts/probe_native_residual_queries.py",
    "scripts/audit_native_residual_queries.py", "scripts/scalar_witnesses.py",
    "scripts/safe_retargeting.py", "scripts/floating_observations.py",
    "scripts/audit_safe_retargeting.py", "scripts/audit_floating_observations.py",
    "scripts/research_log_capsule.py", ".github/workflows/native-residual-queries.yml",
)


def distance(x, s):
    remainder = x % s
    return min(remainder, s - remainder)


def rational(x):
    return [x.numerator, x.denominator]


def emit(path, rows):
    count = 0
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            count += 1
    return count


def normalized():
    for m in range(1, 256, 2):
        for n in range(m):
            epsilon = F(2 * n + 1, 2)
            value = canonical(F(m), epsilon)
            output = [int(distance(value, power(a))) for a in range(10)]
            yield [m, n, int(value), output]


def classification():
    ratios = sorted({F(a, b) for a in range(1, 13) for b in range(1, 7)})
    for exponent in (-2, 0, 2):
        q = power(exponent)
        for ratio_epsilon in (F(1, 2), F(3, 4)):
            epsilon = q * ratio_epsilon
            for ratio in ratios:
                s = ratio * q
                compatible = (ratio.numerator == 1 or
                              ratio.denominator == 1 and ratio.numerator % 2 == 0)
                values = {q * k / 8 for k in range(-64, 65)}
                # Necessity witnesses for all noncompatible positive periods.
                if s < q:
                    values.add(q)
                elif q < s < 2 * q:
                    values.add(q)
                elif s >= 2 * q:
                    k = -(-(s / (2 * q)).numerator // (s / (2 * q)).denominator)
                    values.add(k * q)
                    values.add(s + q / 2)
                records = []
                for x in sorted(values):
                    left = distance(canonical(x, epsilon), s)
                    right = canonical(distance(x, s), epsilon)
                    records.append([rational(x), rational(left), rational(right)])
                yield [exponent, rational(ratio_epsilon), rational(ratio), compatible, records]


def native_words():
    for index, name in enumerate(NAMES):
        low, high = (-11, 11) if index == 0 else (-18, 18)
        for frame in (-8, 0, 8):
            for relative_period in range(low, high + 1):
                for word in range(256):
                    try:
                        decode(word, name)
                    except ValueError:
                        continue
                    output, trace = residual_word(word, name, frame, frame + relative_period)
                    branch, shift, coefficient, bits = trace
                    yield [index, frame, relative_period, word, output,
                           ("zero", "identity", "fold").index(branch), shift, coefficient, bits]


def program(lift, length):
    return [
        ["input", 0], ["input", 1], ["input", length - 1], ["zero"],
        ["abs", 2], ["relu", 2], ["residual", 0, lift],
        ["residual", 1, lift], ["min", 6, 7], ["max", 1, 4],
        ["abs", 8], ["residual", 9, lift - 2], ["min", 10, 11],
        ["max", 12, 3], ["input", 1], ["residual", 14, lift],
        ["min", 15, 13], ["max", 16, 4], ["residual", 17, lift - 1],
    ]


def bf16(x):
    return struct.unpack(">I", struct.pack(">f", float(x)))[0] >> 16


def rejection(label, parent, nodes, **overrides):
    options = dict(epsilon=parent.epsilon, source_id=parent.source_id, epoch=parent.epoch)
    options.update(overrides)
    try:
        evaluate(parent, nodes, **options)
    except (Refused, ValueError) as error:
        return {"label": label, "refused": True, "reason": str(error)}
    return {"label": label, "refused": False}


def source_free():
    fixtures = (
        ((F(9, 8), F(137, 128), F(0), F(1, 8), -F(137, 128)), F(3, 32)),
        ((F(1), power(-20), F(0), -power(-20)), power(-25)),
    )
    for index, (base, budget) in enumerate(fixtures):
        for lift in (-8, 0, 8):
            values = tuple(x * power(lift) for x in base)
            words = [bf16(x) for x in values]
            epsilon = budget * power(lift)
            identity = f"residual:{index}:{lift}"
            stored = encode(words, epsilon, source_id=identity, epoch=7)
            parent = QueryParent(identity, 7, epsilon, stored.format, stored.scale, stored.payload)
            nodes = program(lift, len(words))
            output, ledger = evaluate(parent, nodes, epsilon=epsilon, source_id=identity, epoch=7)
            rejections = [
                rejection("wrong_epsilon", parent, nodes, epsilon=2 * epsilon),
                rejection("wrong_source", parent, nodes, source_id="other"),
                rejection("wrong_epoch", parent, nodes, epoch=8),
            ]
            for op in ("add", "multiply", "argmax"):
                rejections.append(rejection(op, parent, [[op, 0, 0]]))
            for label, malformed in (
                ("future_dependency", [["abs", 0]]),
                ("negative_dependency", [["input", 0], ["abs", -1]]),
                ("coordinate", [["input", len(words)]]),
                ("noninteger_period", [["input", 0], ["residual", 0, "0"]]),
            ):
                rejections.append(rejection(label, parent, malformed))
            bad = 127 if parent.format == NAMES[0] else 124
            rejections.append(rejection("nonfinite", replace(parent, payload=bytes([bad])), [["input", 0]]))
            yield {
                "id": identity, "source_words": words, "source_values": [rational(v) for v in values],
                "epsilon": rational(epsilon), "format": parent.format, "scale": parent.scale,
                "epoch": parent.epoch, "payload": list(parent.payload), "program": nodes,
                "output": list(output), "ledger": ledger, "rejections": rejections,
                "storage": {
                    "common_native_payload": len(words), "additional_raw_source_if_retained": 2 * len(words),
                    "native_payload_only_query_bytes": len(words), "raw_payload_only_query_bytes": 2 * len(words),
                    "encoder_required": True, "raw_consumers_must_be_absent": True,
                    "header_index_and_reencoding_cost": "paid; not measured",
                    "known_query_summary_control": "precompute when producer knows queries; may be smaller",
                    "direct_source_control": "reread original BF16 with support-aware evaluation",
                    "physical_transaction_savings": None, "total_energy_savings": None,
                },
            }


def controls():
    rows = []
    x, s, epsilon = F(3, 2), F(3), F(1, 2)
    rows.append({"label": "nonpot", "left": rational(distance(canonical(x, epsilon), s)),
                 "right": rational(canonical(distance(x, s), epsilon))})
    x, epsilon = F(23, 16), F(1, 16)
    # These two specified nearest integers are not ties at the source; at the
    # coarsened 3/2 tie the even integer is 2.
    rows.append({"label": "signed", "source": rational(x),
                 "canonical_signed": rational(canonical(x - 1, epsilon)),
                 "signed_canonical": rational(canonical(x, epsilon) - 2)})
    value = distance(F(256), F(186))
    rows.append({"label": "native_width", "residual": rational(value),
                 "semantic_left": rational(distance(canonical(F(256), F(1, 2)), F(186))),
                 "semantic_right": rational(canonical(value, F(1, 2))),
                 "native_member": value in _exact_words(NAMES[0])})
    parent = QueryParent("ordinary_rne", 0, F(3, 32), NAMES[0], 0,
                         bytes([_exact_words(NAMES[0])[F(9, 8)]]))
    output, _ = evaluate(parent, [["input", 0], ["residual", 0, 0]],
                         epsilon=parent.epsilon, source_id=parent.source_id, epoch=0)
    rows.append({"label": "ordinary_rne", "source": rational(F(137, 128)),
                 "decoded": rational(F(9, 8)), "within_epsilon": True,
                 "query": rational(decode(output[-1], parent.format)),
                 "raw_canonical_query": rational(canonical(distance(F(137, 128), F(1)), parent.epsilon))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    destination = parser.parse_args().output
    destination.mkdir(parents=True, exist_ok=False)
    try:
        counts = {}
        for name, rows in (("normalized", normalized()), ("classification", classification()),
                           ("native", native_words()), ("queries", source_free()), ("controls", controls())):
            counts[name] = emit(destination / (name + ".jsonl"), rows)
        manifest = {
            "scope": "Exact finite source-free capability; no native cost or general proof claim",
            "counts": counts,
            "sources": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
            "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p.read_bytes()).hexdigest()}
                      for p in sorted(destination.glob("*.jsonl"))},
        }
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        assert sum(p.stat().st_size for p in destination.iterdir()) <= 8 * 1024**2
        print(json.dumps({"producer": "COMPLETE", "counts": counts}))
    except BaseException:
        (destination / "first-producer-failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
