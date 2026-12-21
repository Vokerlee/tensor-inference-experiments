"""Compare positional and count-based exact-lane guards at archived FC2 weights."""

import argparse
from fractions import Fraction
from itertools import accumulate
import json
from pathlib import Path
from statistics import median

from archived_grn_fc2_credit import K, load, operands
from check_shared_dyadic_error import rounded
from conv_lattice_promotion import UNIT, raw_integer
from grn_signed_statistic_update import POSITIONS


WIDTH = 128
BANK_WIDTH = 32
LIMIT = 127
P = 8
B = 8


def leaf(value):
    magnitude = abs(value)
    return magnitude, int(bool(magnitude)), 0, int(not magnitude)


def merge(left, right):
    peak = max(left[0], right[0])
    maximum_exponent = peak.bit_length()
    if not peak:
        return 0, 0, 0, left[3] + right[3]
    high = low = zeros = 0
    for local_peak, top, next_top, zero in (left, right):
        level = local_peak.bit_length()
        if level == maximum_exponent:
            high += top
            low += next_top
        elif level == maximum_exponent - 1:
            low += top
        zeros += zero
    return peak, high, low, zeros


def summarize(values):
    result = (0, 0, 0, 0)
    for value in values:
        result = merge(result, leaf(value))
    return result


def group_exponent(peak):
    exponent = max(0, peak.bit_length() - 1 - (B - 2))
    if peak > LIMIT << exponent:
        exponent += 1
    return exponent


def count_at(summary, threshold, fine_exponent):
    peak, high, low, zeros = summary
    if not fine_exponent:
        return high + low + zeros
    exponent = peak.bit_length() - 1
    assert exponent <= threshold + 1
    return zeros + (high if exponent >= threshold else 0) + (
        low if exponent - 1 >= threshold else 0)


def bf16_integer(word):
    # The archived raw activation is FP32. Convert to BF16 with RNE.
    top = (word + 0x7FFF + ((word >> 16) & 1)) >> 16
    assert (top & 0x7F80) != 0x7F80
    return raw_integer(top)


def sorted_prefix(values):
    return [0, *accumulate(sorted(values))]


def prepare(weights):
    result = []
    for row in weights:
        magnitudes = list(map(abs, row))
        banks = [sorted_prefix(magnitudes[start:start + BANK_WIDTH])
                 for start in range(0, WIDTH, BANK_WIDTH)]
        result.append((row, magnitudes, sorted_prefix(magnitudes), banks))
    return result


def ratio(numerator, denominator):
    return str(Fraction(numerator, denominator))


def compare(values, readers):
    groups = [values[start:start + BANK_WIDTH] for start in range(0, WIDTH, BANK_WIDTH)]
    local = [summarize(group) for group in groups]
    merged = merge(merge(local[0], local[1]), merge(local[2], local[3]))
    assert merged == summarize(values) and merged[0] == max(map(abs, values))
    exponent = group_exponent(merged[0])
    fine_exponent = max(0, exponent + B - P - 2)
    threshold = exponent + B - 3
    if fine_exponent:
        mask = [not x or abs(x).bit_length() - 1 >= threshold for x in values]
        bank_counts = [count_at(summary, threshold, fine_exponent) for summary in local]
        total = count_at(merged, threshold, fine_exponent)
    else:
        mask = [True] * WIDTH
        bank_counts = [BANK_WIDTH] * len(groups)
        total = WIDTH
    assert total == sum(mask) == sum(bank_counts)
    assert bank_counts == [sum(mask[start:start + BANK_WIDTH])
                           for start in range(0, WIDTH, BANK_WIDTH)]
    assert total >= 1
    step = 1 << fine_exponent
    error = [rounded(x, step) - x for x in values]
    exact = [e == 0 for e in error]
    assert all(not guaranteed or precisely for guaranteed, precisely in zip(mask, exact, strict=True))
    maxima = {}
    for weights, absolute, order, orders in readers:
        base = order[-1]
        bounds = {
            "one_witness": base - order[1],
            "one_count": base - order[total],
            "bank_counts": base - sum(prefix[k] for prefix, k in zip(orders, bank_counts, strict=True)),
            "binade_mask": sum(w for w, flag in zip(absolute, mask, strict=True) if not flag),
            "exact_mask": sum(w for w, flag in zip(absolute, exact, strict=True) if not flag),
        }
        dot = abs(sum(w * e for w, e in zip(weights, error, strict=True)))
        assert base >= bounds["one_witness"] >= bounds["one_count"] >= bounds["bank_counts"]
        assert bounds["bank_counts"] >= bounds["binade_mask"] >= bounds["exact_mask"]
        assert 2 * dot <= step * bounds["exact_mask"]
        bounds["cap_only"] = base
        for key, value in bounds.items():
            maxima[key] = max(maxima.get(key, 0), value)
        maxima["observed_dot_times_two"] = max(maxima.get("observed_dot_times_two", 0), 2 * dot)
    base = maxima.pop("cap_only")
    observed = maxima.pop("observed_dot_times_two")
    return dict(exponent=exponent + UNIT, fine_exponent=fine_exponent + UNIT,
                guaranteed_aligned=total, bank_counts=bank_counts,
                exactly_aligned=sum(exact), guard_retained={k: ratio(v, base) for k, v in maxima.items()},
                observed_retained=ratio(observed, step * base))


def run():
    rows = []
    sources = {}
    for block in (0, 1, 2):
        archived = load(block, POSITIONS)
        weights, _, _ = operands(archived)
        sources[str(block)] = archived[-1]
        raw = [bf16_integer(word) for word in archived[0]]
        for start in range(0, K, WIDTH):
            readers = prepare([row[start:start + WIDTH] for row in weights])
            for index, position in enumerate(POSITIONS):
                location = index * K + start
                result = compare(raw[location:location + WIDTH], readers)
                rows.append(dict(block=block, position=position, panel=start // WIDTH, **result))
    assert len(rows) == 108
    medians = {k: str(median([1 - Fraction(row["guard_retained"][k]) for row in rows]))
               for k in rows[0]["guard_retained"]}
    print("median excluded fractions", medians)
    return dict(rows=rows, source_sha256=sources, panel_width=WIDTH, logical_bank_width=BANK_WIDTH,
                median_excluded=medians)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
