"""Preserve complete bounded interval certificates and native source paths."""

import argparse
from bisect import bisect_right
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import traceback

from filter_interval_observer import ConstructionLimit, IntervalObserverBuilder, QueryBudget


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "scripts/filter_interval_observer.py", "scripts/probe_filter_interval_observer.py",
    "scripts/audit_filter_interval_observer.py", "scripts/filter_fraction_reference.py",
    "scripts/audit_binary_filter_observer.py", "scripts/research_log_capsule.py",
    "tests/test_filter_interval_observer.py", ".github/workflows/filter-interval-observer.yml",
)
CONTRACTS = (
    ("custom-p3-expanded", 3, 6, ("0", "1/4", "1"), True),
    ("custom-p4-expanded", 4, 7, ("0", "1/4", "1"), True),
    ("bf16-expanded", 8, 127, ("0", "1/4", "1"), True),
    ("fp32-binary", 24, 127, ("0", "1"), False),
    ("fp32-expanded", 24, 127, ("0", "1/4", "1"), False),
)


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def cell_locator(certificate):
    cells = certificate["cells"]
    starts = [[cell[1] for cell in cells if cell[0] == mode] for mode in (0, 1)]

    def locate(word, mode):
        index = (len(starts[0]) if mode else 0) + bisect_right(starts[mode], word) - 1
        q, low, high = cells[index]
        if q != mode or not low <= word <= high:
            raise ValueError("Source state is outside the certificate")
        return index

    return locate


def complete_graph(builder, certificate, rows):
    locate = cell_locator(certificate)
    for word in range(builder.native.unit + 1):
        for mode, (low, high) in enumerate(builder.bounds):
            if low <= word < high:
                targets = [list(builder.step(word, mode, symbol))
                           for symbol in range(len(builder.alphabet))]
                rows.append([word, mode, locate(word, mode), *targets])


def quarter_family(builder, records):
    precision = builder.native.precision
    zero = builder.alphabet.index(Fraction(0))
    quarter = builder.alphabet.index(Fraction(1, 4))
    previous_threshold = 0
    for extinction in range(1, precision + 1):
        residual = previous_threshold + 1
        value = Fraction(1, 4) + Fraction(residual, 1 << (precision + 1))
        word = builder.native.rounded(value)
        numerator = (1 << (precision - 1)) + residual
        bits = f"{numerator:0{precision + 1}b}"[::-1]
        acquisition_symbols = [builder.alphabet.index(Fraction(int(bit))) for bit in bits]
        acquisition = builder.trace(0, 0, acquisition_symbols)
        if acquisition[-1] != [word, 1]:
            raise ValueError("Reverse-bit native acquisition failed")
        quarter_symbols = [quarter] * extinction
        path = builder.trace(word, 1, quarter_symbols)
        probes = []
        for count, (source_word, mode) in enumerate(path):
            tail = builder.trace(source_word, mode, [zero])
            if tail[-1][1] != int(count < extinction):
                raise ValueError("Quarter extinction did not match its observed guard")
            probes.append(dict(quarters=count, zero_path=tail))
        records.append(dict(extinction=extinction, residual=residual, initial=[word, 1],
                            acquisition_symbols=acquisition_symbols, acquisition=acquisition,
                            quarter_symbols=quarter_symbols, quarters=path, probes=probes))
        previous_threshold = 2 * previous_threshold + int(previous_threshold % 2 == 0)
        if previous_threshold != (1 << (extinction + 1)) // 3:
            raise ValueError("Integer extinction threshold formula failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    if len(args.protocol_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.protocol_sha256):
        raise ValueError("A frozen SHA256 protocol binding is required")
    destination = args.output.resolve()
    if destination.parent != ROOT / "results" or destination.exists():
        raise ValueError("Output must be a fresh direct results child")
    destination.mkdir(parents=True)
    source = dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
                  protocol_sha256=args.protocol_sha256,
                  source_files={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES})
    write_json(destination / "sources.json", source)
    certificates, graphs, families = [], {}, {}

    def save():
        write_json(destination / "certificates.json", certificates)
        write_json(destination / "expanded-graphs.json", graphs)
        write_json(destination / "quarter-families.json", families)

    budget = QueryBudget()
    save()
    for name, precision, bias, alphabet, exhaustive in CONTRACTS:
        record = dict(name=name, precision=precision, bias=bias, alphabet=alphabet,
                      exhaustive=exhaustive, status="not-started")
        certificates.append(record)
        save()
        builder = IntervalObserverBuilder(precision, bias, alphabet, budget=budget)
        try:
            record.update(builder.construct())
            save()
            if exhaustive:
                graphs[name] = []
                complete_graph(builder, record, graphs[name])
                save()
            if "1/4" in alphabet:
                families[name] = []
                quarter_family(builder, families[name])
            record["queries"] = builder.queries
            record["total_queries"] = budget.used
            save()
            print(json.dumps(dict(name=name, status="complete", cells=len(record["cells"]),
                                  reachable=len(record["reachable"]), queries=builder.queries)), flush=True)
        except ConstructionLimit as error:
            record.update(builder.partial(str(error)))
            save()
            print(json.dumps(dict(name=name, status="inconclusive", reason=str(error))), flush=True)
        except Exception:
            failure = builder.partial(traceback.format_exc())
            failure["status"] = "failure"
            record.update(failure)
            save()
            write_json(destination / "first-failure.json", record)
            raise


if __name__ == "__main__":
    main()
