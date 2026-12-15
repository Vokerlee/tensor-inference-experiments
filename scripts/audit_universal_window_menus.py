"""Verify universal admission and disjoint lower-bound witnesses from endpoints."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/universal-window-menus-20261216/protocol.json"
DIGEST = "d4b9d5bfc43a77576f97fe51164ef76f55b38e5fc1c16a3261bf876e2a494c0c"


def alphabet(phases, factors):
    return {
        (int(4 * phases * factor), int(4 * factor * phase))
        for factor, phase in product(factors, range(phases))
    }


def errors(source):
    gap, phase = source
    return (-phase, gap - phase) if phase else (0, 0)


def offset_domain(budget):
    # Source errors have even coordinates. Every boundary and one point of
    # each intervening open interval is represented in these integer units.
    return range(4 * budget + 1)


def accepts(source, budget, offset):
    return any(-offset <= error <= 4 * budget - offset for error in errors(source))


def same_side(scope, budget):
    if not scope:
        return True
    lower, upper = zip(*(errors(source) for source in scope))
    return max(lower) - min(lower) <= 4 * budget or max(upper) - min(upper) <= 4 * budget


def rejected_scope(sources, budget, menu):
    for offset in offset_domain(budget):
        scope = frozenset(source for source in sources if accepts(source, budget, offset))
        if same_side(scope, budget):
            continue
        if not any(all(accepts(source, budget, entry) for source in scope) for entry in menu):
            return offset
    return None


def audit_case(case, sources):
    budget = case["budget"]
    menu = case["menu"]
    assert menu == sorted(set(menu)) and all(offset in offset_domain(budget) for offset in menu)
    assert rejected_scope(sources, budget, menu) is None, (case["phases"], budget)
    assert len(case["witnesses"]) == len(menu)
    previous_end = -1
    for witness in case["witnesses"]:
        scope = [tuple(source) for source in witness["sources"]]
        assert scope and set(scope) <= sources and not same_side(scope, budget)
        first, last = witness["window"]
        assert previous_end < first <= last <= 4 * budget and first % 2 == last % 2 == 0
        previous_end = last
        actual = [offset for offset in offset_domain(budget)
                  if all(accepts(source, budget, offset) for source in scope)]
        assert actual == list(range(first, last + 1)), (scope, first, last, actual)
    return len(offset_domain(budget))


def verify_native_sources():
    # Enumerate positive normal E4 bytes and test adjacency with the fixed scale.
    scale = Fraction(1, 4)
    codes = sorted({scale * Fraction(8 + fraction, 8) * Fraction(2) ** (exponent - 7)
                    for exponent, fraction in product(range(1, 16), range(8))
                    if (exponent, fraction) != (15, 7)})
    successors = dict(zip(codes, codes[1:]))
    count = 0
    for critical_gap, factor in product((1, 2), (Fraction(1, 2), 1, 2, 4)):
        gap = critical_gap * factor
        lower = 8 * gap
        assert successors[lower] == lower + gap
        for phase in range(16):
            value = Fraction(lower) + Fraction(gap) * phase / 16
            data = struct.pack(">f", float(value))
            assert data[-2:] == b"\x00\x00" and Fraction(struct.unpack(">f", data)[0]) == value
            count += 1
    return count


def controls(cases, sources):
    early, late, next_gap = (cases[16, budget] for budget in (14, 15, 8))
    return [
        rejected_scope(sources, early["budget"], early["menu"][1:]),
        rejected_scope(sources, late["budget"], late["menu"][1:]),
        rejected_scope(sources, next_gap["budget"], [offset // 2 for offset in late["menu"]]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    protocol = json.loads(raw)
    cases = {}
    checked_offsets = 0
    with (args.directory / "cases.jsonl").open() as stream:
        for phases in protocol["phase_counts"]:
            sources = alphabet(phases, protocol["gap_factors"])
            for budget in range(phases // 2, phases):
                case = json.loads(next(stream))
                assert (case["phases"], case["budget"]) == (phases, budget)
                checked_offsets += audit_case(case, sources)
                cases[phases, budget] = case
        assert not next(stream, "")
    for row in protocol["native_budget_sequence"]:
        budget = row["relative_budget_numerator"]
        assert Fraction(row["budget"]) == Fraction(budget * row["critical_gap"], 16)
        assert len(cases[16, budget]["menu"]) == row["menu_size"]
    rejected = controls(cases, alphabet(16, protocol["gap_factors"]))
    assert all(offset is not None for offset in rejected), rejected
    result = {
        "status": "complete",
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "protocol_sha256": DIGEST,
        "cases": len(cases),
        "checked_window_signatures": checked_offsets,
        "disjoint_witness_scopes": sum(len(case["witnesses"]) for case in cases.values()),
        "checked_native_words": verify_native_sources(),
        "native_budget_sequence": protocol["native_budget_sequence"],
        "rejected_controls": dict(zip(protocol["controls"], rejected)),
    }
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
