"""Finite two-symbol control for observation and reversible operand placement."""

from fractions import Fraction
from itertools import product
import json
from math import ceil

from compare_format_and_last_read import inverse_service
from native_cohort_arithmetic import execute, f32, fp8_source, word32


LANES = 768
HIGH = 129 / 128
CUTOFF = 512
BIAS = 771
TOLERANCE = Fraction(1, 4)
BYTES_PER_TICK = 256
COUNT_LIMIT = int((BIAS + TOLERANCE - LANES) * 128)


def raw_fixture(count, order):
    values = [HIGH] * count + [1.0] * (LANES - count)
    if order == "reverse":
        values.reverse()
    if order == "stride":
        values = [values[(index * 37) % LANES] for index in range(LANES)]
    return values


def receiver(values, mode):
    if mode == "fp8":
        values = [fp8_source(value, "e4m3fn")[1] for value in values]
    result = f32(0)
    for start in range(0, LANES, 256):
        block = values[start:start + 256]
        words = execute(block, 128 if mode == "bf16" else 256)["outputs"]
        # The inputs, sums and all intermediate values are dyadic and exact.
        exact_sum = sum(block)
        assert word32(exact_sum) == words[0]
        result = f32(result + exact_sum)
    return Fraction(max(result - BIAS, 0))


def observation(values):
    field = 0
    elevated = 0
    for index, value in enumerate(values):
        assert value in (1.0, HIGH)
        if value == HIGH:
            field |= 1 << index
            elevated += 1
    packed = field.to_bytes(LANES // 8, "little")
    reconstructed = [
        HIGH if packed[index // 8] >> (index % 8) & 1 else 1.0
        for index in range(LANES)
    ]
    assert reconstructed == values
    return elevated


def fixture_table():
    rows = []
    for order, expected in product(("ascending", "reverse", "stride"), (0, 384, 416, 417, 768)):
        values = raw_fixture(expected, order)
        error = abs(receiver(values, "bf16") - receiver(values, "fp8"))
        count = observation(values)
        prefix_count = sum(value == HIGH for value in values[:CUTOFF])
        assert count == expected and (error <= TOLERANCE) == (count <= COUNT_LIMIT)
        rows.append(dict(
            order=order, count=count, error=str(error), safe=count <= COUNT_LIMIT,
            range_allows=max(values) == 1 or COUNT_LIMIT == LANES,
            early_allows=prefix_count + LANES - CUTOFF <= COUNT_LIMIT,
        ))
    return rows


def cost_model(rows, capacity, rate):
    """Serial preparation and service, with one resident reusable operand."""
    compute = {mode: inverse_service(width, alias=True)["finish"]
               for mode, width in (("bf16", 128), ("fp8", 256))}
    layouts = {
        "wide": (2 * LANES, {"bf16"}),
        "narrow": (LANES, {"fp8"}),
        "wide-recode": (2 * LANES, {"bf16", "fp8"}),
        "dual": (3 * LANES, {"bf16", "fp8"}),
        "bitset": (LANES + LANES // 8, {"bf16", "fp8"}),
        "implicit-code": (LANES // 8, {"bf16", "fp8"}),
    }
    raw_read = ceil(2 * LANES / BYTES_PER_TICK)
    lane_pass = ceil(LANES / rate)

    def cost(layout, mode, *, certify=False):
        size, menu = layouts[layout]
        if size > capacity or mode not in menu:
            return None
        record_write = ceil(size / BYTES_PER_TICK)
        read = ceil((2 if mode == "bf16" else 1) * LANES / BYTES_PER_TICK)
        # One pass can count during packing. Record traffic and codec
        # service remain charged and serialized in this explicit profile.
        transform = {
            "wide": lane_pass if certify else 0,
            "narrow": lane_pass,
            "wide-recode": lane_pass * int(certify) + lane_pass * int(mode == "fp8"),
            "dual": lane_pass,
            "bitset": lane_pass * (1 + int(mode == "bf16")),
            "implicit-code": 2 * lane_pass,
        }[layout]
        if layout == "wide-recode" and mode == "fp8":
            read = ceil(2 * LANES / BYTES_PER_TICK)
        if (layout == "bitset" and mode == "bf16") or layout == "implicit-code":
            read = ceil(size / BYTES_PER_TICK)
        return raw_read + record_write + read + transform + compute[mode]

    def totals(policy):
        return sum(policy(row) for row in rows)

    def choices(row, layout=None):
        for name in layouts if layout is None else (layout,):
            for mode in ("bf16", "fp8") if row["safe"] else ("bf16",):
                if (time := cost(name, mode)) is not None:
                    yield time

    fixed = totals(lambda row: cost("wide", "bf16"))
    late_options = {layout: totals(lambda row: min(choices(row, layout)))
                    for layout in ("wide", "wide-recode", "dual", "bitset", "implicit-code")
                    if layouts[layout][0] <= capacity}
    early = totals(lambda row: min(choices(row)))
    observers, fallback = {}, {}
    for layout in ("wide-recode", "dual", "bitset", "implicit-code"):
        if layouts[layout][0] > capacity:
            continue
        fallback[layout] = cost(layout, "bf16", certify=True)
        observers[layout] = {
            observer: totals(lambda row: cost(
                layout, "fp8" if row[key] else "bf16", certify=True,
            ))
            for observer, key in (("count", "safe"), ("range", "range_allows"),
                                  ("prefix", "early_allows"))
        }
        assert all(not row["range_allows"] or row["safe"] for row in rows)
        assert all(not row["early_allows"] or row["safe"] for row in rows)
    return dict(capacity=capacity, lanes_per_tick=rate, fixed_bf16=fixed,
                fixed_fp8_valid=all(row["safe"] for row in rows),
                early_oracle=early, late_oracle_by_layout=late_options, observers=observers, fallback=fallback)


def main():
    rows = fixture_table()
    prefix = raw_fixture(350, "ascending")[:CUTOFF]
    witnesses = [prefix + raw_fixture(count, "ascending")[:count]
                 + [1.0] * (LANES - CUTOFF - count) for count in (66, 67)]
    errors = [abs(receiver(row, "bf16") - receiver(row, "fp8")) for row in witnesses]
    assert errors == [Fraction(1, 4), Fraction(33, 128)]
    assert len({tuple(fp8_source(v, "e4m3fn")[0] for v in row) for row in witnesses}) == 1
    held = [row for row in rows if row["order"] == "stride"]
    assert COUNT_LIMIT == 416 and sum(row["safe"] for row in held) == 3
    table = [cost_model(held, capacity, rate)
             for capacity, rate in product((1536, 2304), (32, 4))]
    print(json.dumps(dict(prefix_errors=list(map(str, errors)), rows=rows, models=table), indent=4))


if __name__ == "__main__":
    main()
