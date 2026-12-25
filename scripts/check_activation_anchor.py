"""Adapt Appendix A.3 of Kang et al. to a fixed W8 group and test prefix state."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

from archived_grn_fc2_credit import GRID, N, SPATIAL, load, operands, units
from check_activation_beats import HALF, WIDE, bf16, nearest, project
from check_activation_lift import LEVELS, compare, select


def ceil_ratio(n, d):
    return -(-n // d)


def anchor(peak_numerator, denominator):
    """Round a positive rational in 2^-149 units upward to binary16."""
    exp = max(-14, (peak_numerator // denominator).bit_length() - 150)
    unit = 1 << (149 + exp - 10)
    s = ceil_ratio(peak_numerator, denominator * unit) * unit
    assert 0 < s <= 2047 << (149 + 5)
    return s


def group(x, alpha, numerator):
    mult = max(1, min(8, ceil_ratio(numerator, 16 * 7 * alpha)))
    s = alpha * mult
    code = [max(-8, min(7, nearest(v, s))) for v in x]
    err = sum((v - s * q) ** 2 for v, q in zip(x, code, strict=True))
    return err, [q * mult for q in code]


def variants(x):
    first, second = x[:HALF], x[HALF:]
    p, q = max(map(abs, first)), max(map(abs, second))
    options, cache = {}, {}

    def prepare(side, alpha, level):
        key = side, alpha, level
        if key not in cache:
            src, peak = (first, p) if side == 0 else (second, q)
            cache[key] = group(src, alpha, peak * level)
        return cache[key]

    for i in LEVELS:
        for j in LEVELS:
            alpha = anchor(max(p * i, q * j), 16 * 7 * 8)
            e0, c0 = prepare(0, alpha, i)
            e1, c1 = prepare(1, alpha, j)
            options[i, j] = e0 + e1, alpha, c0 + c1
    return dict(
        common=select(x, 7), anchor=options[16, 16],
        four=min(options[i, i] for i in LEVELS), sixteen=min(options.values()),
    )


def certificate():
    """For every adjacent pair find a legal later maximum between thresholds."""
    alphabet = [(128 + 3 * (q % 40)) << (149 + q // 40 - 7) for q in range(128)]
    assert all(v == bf16(v) for v in alphabet)
    least = None
    for v, w in zip(alphabet, alphabet[1:]):
        p = 112 * v
        step = 1 << (p.bit_length() - 8)
        m = (p // step + 1) * step
        assert m == bf16(m) and m > alphabet[-1]
        alpha = anchor(m, 56)
        assert alphabet[-1] < 7 * alpha
        assert 2 * v < alpha < 2 * w
        margin = F(min(alpha - 2 * v, 2 * w - alpha), 2 * GRID)
        least = margin if least is None else min(least, margin)
        test = [v, w, alphabet[-1]] + [0] * (HALF - 3) + [m] + [0] * (HALF - 1)
        _, actual, codes = variants(test)["anchor"]
        assert actual == alpha and codes[:2] == [0, 1]
    return dict(levels=len(alphabet), threshold_margin=str(least),
                operand_bits=7 * HALF, active_columns=N, accumulation_bits=7 * N)


def leading_determinant(bank):
    """Fraction-free elimination on the first 96 columns of the signed code bank."""
    m = [row[:N] for row in bank]
    sign, divisor = 1, 1
    for i in range(N - 1):
        pivot = next(k for k in range(i, N) if m[k][i])
        if pivot != i:
            m[i], m[pivot] = m[pivot], m[i]
            sign *= -1
        for j in range(i + 1, N):
            for k in range(i + 1, N):
                value = m[j][k] * m[i][i] - m[j][i] * m[i][k]
                m[j][k], rem = divmod(value, divisor)
                assert rem == 0
        divisor = m[i][i]
    assert m[-1][-1]
    return sign * m[-1][-1]


def block_result(block):
    data = load(block, range(SPATIAL))
    _, sources, _ = operands(data)
    bank = [data[4][j * 512:j * 512 + WIDE] for j in range(N)]
    weights = [units(s) for s in data[5][::2]]
    determinant = leading_determinant(bank)
    rows = []
    for source in sources:
        x = [bf16(v) for v in source[:WIDE]]
        targets = project(bank, x)
        row = dict(reference=(0, sum((u * z) ** 2 for u, z in zip(weights, targets))))
        for mode, (se, scale, c) in variants(x).items():
            assert max(map(abs, c)) <= 64
            predicted = project(bank, c)
            error = sum((u * (scale * p - z)) ** 2
                        for u, p, z in zip(weights, predicted, targets, strict=True))
            row[mode] = se, error
        row["cover4"] = row["anchor"]
        rows.append(row)
    result = {}
    for method in ("common", "anchor", "four", "sixteen"):
        stats = compare(rows, method)
        stats["sse_over_anchor"] = stats.pop("sse_over_cover")
        result[method] = stats
    return dict(block=block, rows=len(rows), hashes=data[-1],
                leading_determinant=str(determinant), policies=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = dict(prefix=certificate(), blocks=[])
    for block in (0, 1, 2):
        output["blocks"].append(block_result(block))
        print(f"Checked block {block}", flush=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
