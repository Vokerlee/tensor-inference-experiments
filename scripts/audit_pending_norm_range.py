"""Independent bit-pattern replay of a constructed pending-range report.

Uses binary search over IEEE encodings, without importing producer arithmetic.
Only a declared scalar operator and bounds are checked, not network accuracy.
"""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=16384)
def positive_value(bits):
    exponent, fraction = bits >> 23, bits & ((1 << 23) - 1)
    if exponent == 0:
        return Fraction(fraction, 2**149)
    return Fraction((1 << 23) + fraction) * Fraction(2) ** (exponent - 150)


def rounded(value, direction="nearest"):
    value = Fraction(value)
    if value < 0:
        mode = {"nearest": "nearest", "up": "down", "down": "up"}[direction]
        return -rounded(-value, mode)
    if value > positive_value(0x7F7FFFFF):
        raise OverflowError("finite exact-operation domain exceeded")
    low, high = 0, 0x7F7FFFFF
    while low < high:
        middle = (low + high + 1) // 2
        if positive_value(middle) <= value:
            low = middle
        else:
            high = middle - 1
    below = positive_value(low)
    if below == value or direction == "down":
        return below
    above = positive_value(low + 1)
    if direction == "up":
        return above
    if value - below < above - value:
        return below
    if value - below > above - value:
        return above
    return below if low % 2 == 0 else above


def scale(maximum):
    if maximum == 0:
        return None
    step, exponent = Fraction(1), 0
    while 127 * step < maximum:
        step *= 2
        exponent += 1
    while 127 * step / 2 >= maximum:
        step /= 2
        exponent -= 1
    return exponent


def replay(row):
    d, g, b = (tuple(map(Fraction, row[key])) for key in ("centered", "gains", "shifts"))
    r = Fraction(row["reciprocal"])
    values = tuple(rounded(rounded(rounded(x * r) * gain) + shift)
                   for x, gain, shift in zip(d, g, b, strict=True))
    maximum = max(map(abs, values))
    groups = {}
    for index, shift in enumerate(b):
        key = 0 if min(b) == max(b) else min(row["bins"] - 1, int((shift - min(b)) * row["bins"] / (max(b) - min(b))))
        groups.setdefault(key, []).append(index)
    endpoints, witnesses = [], set()
    for indices in groups.values():
        lower = min((rounded(d[i] * g[i], "down"), i) for i in indices)
        upper = max((rounded(d[i] * g[i], "up"), -i) for i in indices)
        witnesses.update((lower[1], -upper[1]))
        endpoints.append((lower[0], upper[0], min(b[i] for i in indices), max(b[i] for i in indices)))
    u, eta = Fraction(1, 2**24), Fraction(1, 2**149)

    def add(a, c):
        return rounded(a + c, "up")

    def mul(a, c):
        return rounded(a * c, "up")

    product = mul(r, max(max(abs(lo), abs(hi)) for lo, hi, _, _ in endpoints))
    first = add(mul(u, product), mul(max(map(abs, g)), eta))
    second = add(add(first, mul(u, add(product, first))), eta)
    error = add(add(second, mul(u, add(add(product, max(map(abs, b))), second))), eta)
    upper = Fraction(0)
    for lo, hi, b_lo, b_hi in endpoints:
        lower_endpoint = rounded(rounded(r * lo, "down") + b_lo, "down")
        upper_endpoint = add(mul(r, hi), b_hi)
        upper = max(upper, abs(lower_endpoint), abs(upper_endpoint))
    upper = add(upper, error)
    lower = max(abs(values[i]) for i in witnesses)
    expected = dict(maximum=str(maximum), lower=str(lower), upper=str(upper), error=str(error),
                    lower_scale=scale(lower), upper_scale=scale(upper),
                    reference_scale=scale(maximum), admitted=scale(lower) == scale(upper),
                    witnesses=len(witnesses), nonempty_bins=len(groups))
    assert lower <= maximum <= upper
    assert all(row[key] == value for key, value in expected.items()), expected
    # A containing conservative scale cannot clip these scalar outputs.
    upper_step = Fraction(2) ** scale(upper)
    assert all(abs(round(value / upper_step)) <= 127 for value in values)
    if row["admitted"] and maximum:
        original_step = Fraction(2) ** scale(maximum)
        assert all(round(value / original_step) == round(value / upper_step) for value in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    assert report["status"] == "complete" and len(report["cases"]) == 2228
    for row in report["cases"]:
        replay(row)
    totals = {}
    for name in sorted({row["name"] for row in report["cases"]}):
        rows = [row for row in report["cases"] if row["name"] == name]
        totals[name] = dict(rows=len(rows), admitted=sum(row["admitted"] for row in rows),
                           fallback=sum(not row["admitted"] for row in rows),
                           conservative_scale_excess_histogram=dict(Counter(
                               str(row["upper_scale"] - row["reference_scale"])
                               for row in rows if row["reference_scale"] is not None)))
    assert totals == report["totals"]
    for item in report["costs"]:
        width, bins = item["width"], item["bins"]
        assert item["per_row_endpoint_index_bytes"] == 16 * bins
        assert item["per_value_directed_products"] == 2 * width
        assert item["baseline_local_y_write_read_bytes"] == 8 * width
        assert item["register_retained_control_avoidable_replay_bytes"] == 0
        assert item["guaranteed_hbm_bytes_saved"] == 0
    result = dict(status="complete", rows=len(report["cases"]),
                  admitted=sum(row["admitted"] for row in report["cases"]),
                  finite_maximum_and_bounds_replayed=True, integer_codes_checked=True,
                  model_quality_and_hardware_performance_checked=False)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
