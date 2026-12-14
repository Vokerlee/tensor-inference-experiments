"""Preserve finite conditional-observer evidence using the frozen prior seed."""

import argparse
import base64
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import subprocess
import zipfile

from action_observations import FORMATS, ActionState, from_verified_fields, merge
from action_policy_scales import policy_scales, select
from conditional_action_observer import acquire
from directed_packing import from_bf16
from floating_observations import ceil_log, power
from probe_floating_observations import encoded, packed, save


ROOT = Path(__file__).resolve().parents[1]
SEED = "reports/statistics/2026-12-14-floating-observations/evidence.zip"
SEED_HASH = "3faf912ebbba2f855e4cc58dedfb584c4f8a3194397360f3449ef4067a274da8"
FILES = ["scripts/action_observations.py", "scripts/conditional_action_observer.py",
         "scripts/action_policy_scales.py", "scripts/probe_action_observations.py",
         "scripts/audit_action_observations.py", "tests/test_action_observations.py",
         ".github/workflows/action-observations.yml", "scripts/research_log_capsule.py"]


def unpacked(value, code):
    raw = base64.b64decode(value, validate=True)
    return struct.unpack("<" + code * (len(raw) // struct.calcsize(code)), raw)


def fixtures():
    cases = {
        "empty": (), "zero": (F(0),), "ones": (F(1),),
        "tiny": (power(-25),), "p3_fail": (F(1), F(9, 8)),
        "p3_pass": (F(1), F(1, 8)), "p4_fail": (F(1), F(17, 16)),
        "p4_pass": (F(1), F(1, 16)), "e5_only": (power(-25), F(1)),
        "combined_refusal": (power(-25), F(1), F(9, 8)),
        "tight_conflict": (9 * power(-11), F(1), power(-18)),
        "zeros_inside": (F(0), power(-25), F(0), F(1)),
        "native_limits": (power(-133), 127 * power(-133), power(-126), 255 * power(120)),
        "tiny_tail_support": (power(-100),),
        "row_p3": (F(1),) * 128 + (F(9, 8),) * 128,
        "row_e5": (power(-25),) * 128 + (F(1),) * 128,
        "early_refusal": (F(17, 16),) + (F(1),) * 255,
        "late_refusal": (F(1),) * 255 + (F(17, 16),),
    }
    for name in ("p3_fail", "e5_only", "native_limits", "tight_conflict"):
        cases["negative_" + name] = tuple(-x for x in cases[name])
    rows = [(name, values, epsilon) for epsilon in (power(-26), F(3, 8))
            for name, values in cases.items()]
    rows += [("transform_D", (F(3, 2),), F(1, 16)),
             ("transform_E", (F(3, 2), F(17, 16)), F(1, 16)),
             ("transform_2D", (F(3),), F(1, 16)),
             ("transform_2E", (F(3), F(17, 8)), F(1, 16)),
             ("delete_D", (F(17, 8), F(1)), power(-26)),
             ("delete_E", (F(17, 8), F(9, 8)), power(-26)),
             ("extreme_epsilon", (255 * power(120),), power(124)),
             ("subnormal_epsilon", (power(-133),), power(-150))]
    return rows


def menus(epsilon):
    result = {}
    logarithm = ceil_log(epsilon)
    floor = logarithm - (epsilon < power(logarithm))
    b = max(-132, floor + 2)
    for name, shift, extra in ((FORMATS[0], 0, 8), (FORMATS[1], 7, 22)):
        low, high = sorted((b + extra, 120))
        result[name] = dict(all=list(range(-170, 161)), empty=[],
            gappy=[a for a in range(-170, 161) if a % 7 == 3],
            lower_tail=[low - shift - 3, low - shift - 1],
            upper_tail=[high - shift + 1, high - shift + 3],
            both_tails=[low - shift - 1, high - shift + 1])
    return result


def native(seed):
    words = unpacked(seed["words"], "H")
    result = []
    for row in seed["observations"]:
        epsilon = F(*row["epsilon"])
        failures = unpacked(row["failures"], "h")
        precisions = unpacked(row["precisions"], "B")
        cs, shapes = [], []
        for word, failure, precision in zip(words, failures, precisions, strict=True):
            maximum = abs(F(from_bf16(word)))
            state = from_verified_fields(maximum, None if failure == 32767 else failure,
                                         precision, epsilon)
            cs.append(state.c)
            shapes.append(state.shape)
        result.append(dict(epsilon=epsilon, c=packed(cs, "h"), shape=packed(shapes, "B")))
    return dict(seed_sha256=SEED_HASH, word_count=len(words), observations=result)


def streams():
    rows = []
    for name, values, epsilon in fixtures():
        runs = []
        for size in (1, 2, 64, 128):
            state, trace = acquire(values, epsilon, chunk_size=size)
            half = len(values) // 2
            left = acquire(values[:half], epsilon)[0]
            right = acquire(values[half:], epsilon)[0]
            joined = merge(left, right)
            assert joined == state
            runs.append(dict(chunk_size=size, state=[state.c, state.shape], trace=trace,
                             merged=[joined.c, joined.shape]))
        policies = []
        support = menus(epsilon)
        for menu in support[FORMATS[0]]:
            allowed = {book: support[book][menu] for book in FORMATS}
            for priority in (FORMATS, FORMATS[::-1]):
                policies.append(dict(menu=menu, priority=priority,
                    pruned={book: policy_scales(epsilon, book, allowed[book]) for book in FORMATS},
                    selected=select(state, allowed, priority=priority)))
        rows.append(dict(name=name, source=values, epsilon=epsilon, runs=runs,
                         support=support, policies=policies))
    return rows


def joins(records):
    groups = {}
    for index, row in enumerate(records):
        if len(row["source"]) <= 5:
            groups.setdefault(row["epsilon"], []).append(index)
    result = []
    states = [ActionState(row["epsilon"], *row["runs"][0]["state"]) for row in records]
    for indices in groups.values():
        for size in (2, 3):
            for selection in product(indices, repeat=size):
                a, b = states[selection[0]], states[selection[1]]
                state = merge(a, b)
                if size == 3:
                    c = states[selection[2]]
                    state = merge(state, c)
                    assert state == merge(a, merge(b, c))
                result.append([selection, [state.c, state.shape]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    seed_bytes = (ROOT / SEED).read_bytes()
    assert sha256(seed_bytes).hexdigest() == SEED_HASH
    with zipfile.ZipFile(ROOT / SEED) as archive:
        fixed = json.loads(archive.read("fixed.json"))
    save(args.output / "native.json", native(fixed))
    records = streams()
    save(args.output / "streams.json", records)
    merged = joins(records)
    save(args.output / "joins.json", merged)
    report = dict(source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        files={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
        seed=SEED, seed_sha256=SEED_HASH, fixtures=len(records), joins=len(merged),
        old_source_bindings=json.loads((ROOT / SEED).with_name("manifest.json").read_text())["source_files"],
        scope="finite conditional decisions and work ledger; no native, energy or task-quality claim")
    save(args.output / "report.json", report)
    print(json.dumps(encoded(report), sort_keys=True))


if __name__ == "__main__":
    main()
