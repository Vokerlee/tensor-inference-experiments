"""Frozen finite checks for context summaries and a two-binade order family."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

from rounded_block_summary import prepare

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("rounded_block_summary.py", "probe_continuation_summary.py",
           "audit_continuation_summary.py", "research_log_capsule.py")
ALPHABET = (Fraction(-5, 4), Fraction(-1, 2), Fraction(1, 4),
            Fraction(1, 2), Fraction(5, 4))
BLOCKS = ((1, 2, 2, 1, 1, 1), (2, 1, 2, 1, 1, 1))


def native_positive(code: int, precision: int) -> int:
    """Integer-code RNE, used only for the nonnegative two-binade family."""
    if code < 0:
        raise ValueError("this producer path admits nonnegative codes only")
    shift = max(0, code.bit_length() - precision)
    quantum = 1 << shift
    quotient, remainder = divmod(code, quantum)
    quotient += int(2 * remainder > quantum or
                    (2 * remainder == quantum and quotient & 1))
    return quotient * quantum


def accumulate(tape, initial, precision):
    code = initial
    for term in tape:
        code = native_positive(code + term, precision)
    return code


def four_chain(tape, precision):
    chains = [accumulate(tape[offset::4], 0, precision) for offset in range(4)]
    pairs = [native_positive(chains[i] + chains[i + 1], precision) for i in (0, 2)]
    return native_positive(sum(pairs), precision)


def fixed_grid_records():
    records = []
    for length in range(4):
        for tape in product(ALPHABET, repeat=length):
            summary = prepare(tape, 5)
            outputs = []
            for initial in range(17, 32):
                try:
                    outputs.append(summary.apply(initial))
                except ValueError:
                    outputs.append(None)
            records.append(dict(tape=[[v.numerator, v.denominator] for v in tape],
                                summary=summary.record(), outputs=outputs))
    return dict(precision=5, initial_codes=list(range(17, 32)), records=records)


def large_patterns(length):
    mask = (1 << length) - 1
    alternating = sum(1 << i for i in range(0, length, 2))
    words = {0, mask, alternating, alternating ^ mask}
    for i in range(length):
        words.update((1 << i, mask ^ (1 << i)))
    for i in range(16):
        data = sha256(f"continuation-summary-v1/{i}".encode()).digest()
        words.add(int.from_bytes(data, "little") & mask)
    return sorted(words)


def family_records():
    groups = []
    for precision, maximum in ((5, 1), (6, 3), (7, 7), (8, 8), (24, 21)):
        for length in (range(1, maximum + 1) if precision != 24 else (21,)):
            records = []
            patterns = range(1 << length) if precision != 24 else large_patterns(length)
            for word in patterns:
                bits = [(word >> i) & 1 for i in range(length)]
                tape = [term for bit in bits for term in BLOCKS[bit]]
                if precision == 24:
                    tape += [0, 0]
                boundary = 1 << precision
                outputs = [accumulate(tape, boundary - 8 * i, precision)
                           for i in range(length + 1)]
                records.append(dict(bits=bits, tape=tape, outputs=outputs,
                                    zero_ordered=accumulate(tape, 0, precision),
                                    zero_four_chain=four_chain(tape, precision)))
            groups.append(dict(precision=precision, blocks=length,
                               exhaustive=precision != 24, records=records))
    return groups


def build():
    return fixed_grid_records(), family_records()


def run(output):
    output = output.resolve()
    output.relative_to(ROOT / "results")
    status_command = ["git", "-c", "index.threads=1", "-c", "core.preloadIndex=false",
                      "status", "--porcelain"]
    if subprocess.check_output(status_command, cwd=ROOT):
        raise ValueError("commit the experiment before collecting evidence")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema=1, status="running", python=platform.python_version(),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         text=True).strip(),
        sources={name: sha256((ROOT / "scripts" / name).read_bytes()).hexdigest()
                 for name in SOURCES},
        contract=dict(rounding="binary nearest-even", fixed_grid="strict normal binade",
                      later_context="selected after preprocessing", source_after_query=False,
                      products="already available; preparation is paid",
                      fp32_case="K128/N128 all-one receiving columns, shared column proof"),
        claims=dict(general_proof=False, novelty=False, neural_prevalence=False,
                    simulator_speedup=False, target_energy=False),
    )
    destination = output / "report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    try:
        grid, groups = build()
        (output / "grid.json").write_text(json.dumps(grid, separators=(",", ":")) + "\n")
        (output / "families.json").write_text(json.dumps(groups, separators=(",", ":")) + "\n")
        report.update(status="complete", grid_tapes=len(grid["records"]),
                      grid_queries=sum(len(row["outputs"]) for row in grid["records"]),
                      family_groups=len(groups),
                      family_tapes=sum(len(group["records"]) for group in groups),
                      family_queries=sum(len(row["outputs"]) for group in groups
                                         for row in group["records"]),
                      logical_state=dict(fixed_grid_integer_fields=6,
                                         lower_bound_bits="n for K=6*n; no post-query source",
                                         physical_packing_measured=False))
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["files"] = {name: dict(bytes=(output / name).stat().st_size,
                                      sha256=sha256((output / name).read_bytes()).hexdigest())
                           for name in ("grid.json", "families.json") if (output / name).exists()}
        destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in
                      ("status", "grid_tapes", "grid_queries", "family_tapes", "family_queries")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
