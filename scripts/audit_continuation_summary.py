"""Independent rational verification; no producer or summary imports."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def power(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def round_significand(value, precision):
    """Round an exact rational using its binary exponent and significand bits."""
    value = Fraction(value)
    if not value:
        return value
    sign = -1 if value < 0 else 1
    absolute = abs(value)
    exponent = absolute.numerator.bit_length() - absolute.denominator.bit_length()
    if absolute < power(exponent):
        exponent -= 1
    spacing = power(exponent - precision + 1)
    ratio = absolute / spacing
    integer, fraction = divmod(ratio.numerator, ratio.denominator)
    if fraction * 2 > ratio.denominator or (fraction * 2 == ratio.denominator and integer % 2):
        integer += 1
    return sign * integer * spacing


def trajectory(tape, initial, precision):
    values = [Fraction(initial)]
    for term in tape:
        values.append(round_significand(values[-1] + term, precision))
    return values


def audit_grid(grid):
    require(grid["precision"] == 5 and grid["initial_codes"] == list(range(17, 32)),
            "fixed-grid domain changed")
    alphabet = (Fraction(-5, 4), Fraction(-1, 2), Fraction(1, 4),
                Fraction(1, 2), Fraction(5, 4))
    expected = {tuple(tape) for size in range(4) for tape in product(alphabet, repeat=size)}
    observed = set()
    accepted = rejected = steps = 0
    for record in grid["records"]:
        tape = tuple(Fraction(*item) for item in record["tape"])
        require(tape in expected and tape not in observed, "missing, extra or duplicate grid tape")
        observed.add(tape)
        expected_outputs = []
        by_parity = [[], []]
        for initial in grid["initial_codes"]:
            path = trajectory(tape, initial, 5)
            steps += len(tape)
            valid = all(17 <= value <= 31 for value in path)
            if valid:
                require(path[-1].denominator == 1, "valid grid result is not integral")
                result = int(path[-1])
                accepted += 1
                by_parity[initial % 2].append((initial, result))
            else:
                result = None
                rejected += 1
            expected_outputs.append(result)
        require(record["outputs"] == expected_outputs, "native query/domain mismatch")
        expected_summary = []
        for parity, pairs in enumerate(by_parity):
            if not pairs:
                expected_summary.append(None)
                continue
            offsets = {result - initial for initial, result in pairs}
            require(len(offsets) == 1, "native displacement depends on more than parity")
            lower, upper = pairs[0][0], pairs[-1][0]
            require([initial for initial, _ in pairs] == list(range(lower, upper + 1, 2)),
                    "native admissible domain is not a parity interval")
            expected_summary.append([offsets.pop(), lower, upper])
        require(record["summary"] == expected_summary, "summary offset or complete domain changed")
    require(observed == expected, "grid enumeration incomplete")
    return dict(tapes=len(observed), accepted=accepted, rejected=rejected, queries=accepted + rejected,
                native_additions=steps)


def audit_family_group(group):
    precision, length = group["precision"], group["blocks"]
    require(precision >= 5 and 1 <= length < (1 << (precision - 4)),
            "family leaves the proved parameter domain")
    boundary = 1 << precision
    signatures, words, histogram = set(), set(), None
    queries = steps = bf16_lift_queries = 0
    for record in group["records"]:
        bits = record["bits"]
        require(len(bits) == length and all(type(bit) is int and bit in (0, 1) for bit in bits),
                "invalid order word")
        word = sum(bit << i for i, bit in enumerate(bits))
        require(word not in words, "duplicate order word")
        words.add(word)
        tape = [item for bit in bits for item in
                ((1, 2, 2, 1, 1, 1) if bit == 0 else (2, 1, 2, 1, 1, 1))]
        if precision == 24:
            require(length == 21, "the fixed native lifting is K128 only")
            tape.extend((0, 0))
        require(record["tape"] == tape, "source order or values changed")
        current_histogram = sorted(Counter(tape).items())
        histogram = current_histogram if histogram is None else histogram
        require(current_histogram == histogram, "source histogram is not common")
        zero_path = trajectory(tape, 0, precision)
        require(zero_path[-1] == record["zero_ordered"] == record["zero_four_chain"] == 8 * length,
                "zero-initialized primitive result changed")
        # Every nonnegative partial sum is an integer <=8*n<2**(p-1):
        # this also proves exactness for every binary reduction tree on this tape.
        require(sum(tape) == 8 * length < (1 << (precision - 1)), "exact-tree domain changed")
        outputs = []
        for i in range(length + 1):
            initial = boundary - 8 * i
            path = trajectory(tape, initial, precision)
            require(all(boundary // 2 < value < 2 * boundary for value in path),
                    "context path leaves the two adjacent binades")
            predicted = boundary + 4 * (length - i + sum(bits[i:]))
            require(path[-1] == predicted, "two-binade suffix-count formula failed")
            outputs.append(int(path[-1]))
            steps += len(tape)
            queries += 1
            if precision == 24:
                scale = Fraction(1, 1 << 23)
                require(all(round_significand(term * scale, 8) == term * scale for term in tape),
                        "a physical product term is not BF16-representable")
                scaled = trajectory([term * scale for term in tape], initial * scale, 24)
                require(scaled[-1] == path[-1] * scale, "binary32 scaling changed rounding")
                small = round_significand(scaled[-1] - 2, 24)
                require(round_significand(small, 8) == small,
                        "BF16 after the common scalar suffix loses a query")
                require(round_significand(scaled[-1], 8) == 2,
                        "the alternative early BF16 data cut no longer coalesces")
                bf16_lift_queries += 1
        require(record["outputs"] == outputs, "saved native outputs changed")
        require([((outputs[i] - outputs[i + 1]) // 4) - 1 for i in range(length)] == bits,
                "continuation queries fail to distinguish the order word")
        signature = tuple(outputs)
        require(signature not in signatures, "two order words have the same continuation function")
        signatures.add(signature)
    if group["exhaustive"]:
        require(words == set(range(1 << length)), "binary family is not exhaustively enumerated")
    else:
        require(precision == 24 and len(words) >= 46, "fixed native pattern coverage incomplete")
        mask = (1 << length) - 1
        alternating = sum(1 << i for i in range(0, length, 2))
        prescribed = {0, mask, alternating, alternating ^ mask}
        prescribed.update(1 << i for i in range(length))
        prescribed.update(mask ^ (1 << i) for i in range(length))
        prescribed.update(int.from_bytes(sha256(f"continuation-summary-v1/{i}".encode()).digest(),
                                          "little") & mask for i in range(16))
        require(words == prescribed, "fixed native hashed-word protocol changed")
        require({0, (1 << length) - 1}.issubset(words), "constant native words missing")
        for i in range(length):
            require((1 << i) in words and (((1 << length) - 1) ^ (1 << i)) in words,
                    "native singleton or complement control missing")
    return dict(precision=precision, blocks=length, exhaustive=group["exhaustive"],
                tapes=len(words), signatures=len(signatures), queries=queries,
                native_additions=steps, bf16_lift_queries=bf16_lift_queries,
                common_histogram=histogram, zero_result=8 * length)


def audit(directory):
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "complete", "incomplete producer report")
    for name in ("grid.json", "families.json"):
        data = (directory / name).read_bytes()
        require(report["files"][name] == dict(bytes=len(data), sha256=sha256(data).hexdigest()),
                "evidence bytes changed")
    for name, digest in report["sources"].items():
        require(Path(name).name == name, "source path escapes scripts")
        require(sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest,
                "executed source changed")
    grid = audit_grid(json.loads((directory / "grid.json").read_text()))
    groups = json.loads((directory / "families.json").read_text())
    expected = {(p, n) for p, maximum in ((5, 1), (6, 3), (7, 7), (8, 8))
                for n in range(1, maximum + 1)} | {(24, 21)}
    require({(g["precision"], g["blocks"]) for g in groups} == expected and len(groups) == len(expected),
            "family parameter enumeration changed")
    families = [audit_family_group(group) for group in groups]
    result = dict(status="passed", grid=grid, families=families,
                  family_tapes=sum(g["tapes"] for g in families),
                  family_queries=sum(g["queries"] for g in families),
                  native_additions=sum(g["native_additions"] for g in families),
                  producer_imported=False, summary_imported=False,
                  all_saved_queries_replayed=True, general_proof=False,
                  neural_model=False, hardware_timing=False)
    require(report["grid_tapes"] == grid["tapes"] and report["grid_queries"] == grid["queries"],
            "producer grid counts changed")
    require(report["family_tapes"] == result["family_tapes"] and
            report["family_queries"] == result["family_queries"], "producer family counts changed")
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "family_tapes", "family_queries")}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
