"""Independent exact replay; no producer, NumPy, descriptor or codec imports.

BF16 conversion uses nearest-neighbour search over representable words. The
producer instead rounds an exact rational to an exponent-selected grid.
"""

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import struct
import subprocess


ROOT = Path(__file__).resolve().parents[1]
AMPLITUDE, EPSILON, ALPHA, STEP = F(1, 256), F(1, 128), F(16127, 16384), F(1, 64)
MODES = ("gradual", "flush")


def power(exp):
    return F(2**exp) if exp >= 0 else F(1, 2**-exp)


def pair(value):
    return [value.numerator, value.denominator]


def binary64_value(word):
    assert isinstance(word, str) and len(word) == 16
    bits = int(word, 16)
    exponent, significand = (bits >> 52) & 2047, bits & (2**52 - 1)
    assert exponent != 2047
    value = significand * power(-1074) if not exponent else (2**52 + significand) * power(exponent - 1075)
    return -value if bits >> 63 else value


def bf16_value(word):
    assert type(word) is int and 0 <= word <= 65535
    exponent, significand = (word >> 7) & 255, word & 127
    assert exponent != 255
    value = significand * power(-133) if not exponent else (128 + significand) * power(exponent - 134)
    return -value if word >> 15 else value


def nearest_bf16(binary64, mode):
    assert mode in MODES
    value = abs(binary64_value(binary64))
    sign = (int(binary64, 16) >> 63) << 15
    assert value <= 2
    lower, upper = 0, 0x7F7F
    while lower < upper:
        middle = (lower + upper) // 2
        if bf16_value(middle) < value:
            lower = middle + 1
        else:
            upper = middle
    candidates = (lower,) if not lower else (lower - 1, lower)
    chosen = min(candidates, key=lambda raw: (abs(bf16_value(raw) - value), raw & 1))
    return sign | (0 if mode == "flush" and chosen < 128 else chosen)


def families():
    return {
        "common-column": ((1, 1, 1),),
        "selector": ((0, 0, 2),),
        "contrast": ((1, -1, 0),),
        "two-selectors": ((1, 0, 0, 0), (0, 1, 0, 0)),
        "identity": ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        "signed-six": ((1, 0, -1, 2, 0, 1), (0, 1, 1, 0, -2, 1), (1, -1, 0, 1, 1, 0)),
        "native-width-selector": tuple(tuple(int(column == row) for column in range(255)) for row in range(128)),
    }


def static_reference(weights):
    n, p = len(weights[0]), len(weights)
    # Explicit centering differs from the producer's two-moment subtraction.
    centered = sum(sum((F(value) - F(sum(row), n))**2 for value in row) for row in weights)
    squares = sum(value**2 for column in zip(*weights) for value in column)
    sums = sum(sum(row)**2 for row in weights)
    rank = p if 1 <= p <= n - 2 else None
    defect = None if rank is None else centered**2 * 2 * F(n - 1 - rank, rank * (n - 1) * min(2 * rank, n - 1))
    return {
        "weight_square_sum": squares, "row_sum_square_sum": sums,
        "centered_energy": pair(centered), "rank_upper": rank,
        "defect_floor_squared": None if defect is None else pair(defect),
        "information_floor_squared": None if defect is None else pair(AMPLITUDE**4 * ALPHA**2 * defect / 4),
    }


def exact_energy(weights, values):
    return sum(sum(value * weight for value, weight in zip(values, row) if weight)**2 for row in weights)


def control_inputs():
    positives = [power(-135), power(-134), power(-133), 3 * power(-134),
                 power(-126) - power(-134), power(-126), F(511, 512), F(257, 256),
                 F(259, 256), F(257, 256) + power(-30)]
    # All stimuli are exactly representable in binary64, including signed zeros.
    return ["0000000000000000", "8000000000000000"] + [
        struct.pack(">d", float(sign * value)).hex() for value in positives for sign in (1, -1)
    ]


def audit(report):
    assert report["status"] == "complete" and report["schema"] == "source-observer-floor-v1"
    assert report["constants"] == {"amplitude": pair(AMPLITUDE), "epsilon": pair(EPSILON),
                                   "alpha": pair(ALPHA), "step": pair(STEP)}
    controls = report["codec_controls"]
    expected_controls = [{"input_binary64": word, "mode": mode, "bf16_word": nearest_bf16(word, mode)}
                         for word in control_inputs() for mode in MODES]
    assert controls == expected_controls
    matrices = families()
    rows = report["receivers"]
    assert [row["name"] for row in rows] == list(matrices)
    results = []
    for row in rows:
        weights = matrices[row["name"]]
        n, p = len(weights[0]), len(weights)
        assert (row["n"], row["p"]) == (n, p)
        reference = static_reference(weights)
        assert row["descriptor"] == reference
        permutation = row["permutation"]
        assert all(type(index) is int for index in permutation)
        assert sorted(permutation) == list(range(n))
        direction, scaled = row["direction_binary64"], row["scaled_binary64"]
        assert len(direction) == len(scaled) == n
        assert [binary64_value(word) * AMPLITUDE for word in direction] == [binary64_value(word) for word in scaled]
        proposal = row["proposal"]
        if n == 255:
            expected_permutation = list(range(n))
            expected_permutation[0], expected_permutation[128] = 128, 0
            assert permutation == expected_permutation
            assert [binary64_value(word) for word in direction] == [F(1)] + [F(0)] * 254
            assert proposal == {"kind": "prescribed-exchange", "permutations": 1}
        else:
            factorial = 1
            for index in range(2, n + 1):
                factorial *= index
            assert proposal["kind"] == "offline-fp64-proposal-only" and proposal["permutations"] == factorial
            assert isinstance(proposal["uncertified_defect_estimate"], (int, float))
            assert 0 <= proposal["uncertified_defect_estimate"] < 1000
        assert [outcome["mode"] for outcome in row["outcomes"]] == list(MODES)
        for outcome in row["outcomes"]:
            mode = outcome["mode"]
            first = [nearest_bf16(word, mode) for word in scaled]
            second = [first[permutation.index(index)] for index in range(n)]
            assert outcome["source_a"] == first + [0x3F80]
            assert outcome["source_b"] == second + [0x3F80]
            assert sorted(first) == sorted(second)
            values_a, values_b = [list(map(bf16_value, words)) for words in (first, second)]
            norm_squared = sum(value**2 for value in values_a)
            assert norm_squared <= (AMPLITUDE * (1 + EPSILON))**2
            assert max(map(abs, values_a)) < STEP / 2
            codes = [[round(value / STEP) for value in values] + [64] for values in (values_a, values_b)]
            assert codes == [[0] * n + [64]] * 2 and outcome["codes"] == codes
            assert max(map(abs, values_a + [F(1)])) == max(map(abs, values_b + [F(1)])) == 1
            energies = [exact_energy(weights, values) for values in (values_a, values_b)]
            half_gap_squared = ((energies[0] - energies[1]) / 2)**2
            floor = reference["information_floor_squared"]
            realized = None if floor is None else half_gap_squared >= F(*floor)
            assert outcome["energies"] == list(map(pair, energies))
            assert outcome["half_gap_squared"] == pair(half_gap_squared)
            assert outcome["free_norm_squared"] == pair(norm_squared)
            assert outcome["floor_realized"] is realized
            if row["name"] in ("common-column", "identity"):
                assert energies[0] == energies[1]
            results.append({"name": row["name"], "mode": mode, "floor_realized": realized,
                            "floor_squared": floor, "half_gap_squared": pair(half_gap_squared),
                            "positive_floor": floor is not None and F(*floor) > 0})
    positive = [item for item in results if item["positive_floor"]]
    return {"status": "complete", "schema": "source-observer-floor-audit-v1",
            "receivers": len(rows), "codec_controls": len(controls), "outcomes": len(results),
            "positive_floor_outcomes": len(positive),
            "positive_floor_realized": sum(item["floor_realized"] for item in positive),
            "inapplicable_floor_outcomes": sum(item["floor_realized"] is None for item in results),
            "scope": "Exact replay of fixed synthetic pairs; squared numerical error is not physical energy",
            "all_outcomes": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "report.json").read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert report["source"]["experiments"] == {"commit": revision, "dirty": False}
    for name, expected in report["source"]["source_sha256"].items():
        assert Path(name).name == name
        assert hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == expected
    summary = audit(report)
    (directory / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "all_outcomes"}))


if __name__ == "__main__":
    main()
