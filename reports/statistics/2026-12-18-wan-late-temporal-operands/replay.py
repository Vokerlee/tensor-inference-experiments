"""Price source lifetime and late choices on the archived Wan temporal windows."""

import argparse
from bisect import bisect_left
import gzip
from itertools import chain
import json
from pathlib import Path

from audit_wan_joint_temporal_cells import captured_cases, output_pair, receive, relative
from contrast_operand_lowering import INPUT, round_binary, transform
from joint_temporal_cells import WIDTH, encode, native_grid, spans

DIVISORS = (16, 32, 64, 128)
CAPS = (10 * 1024, 12 * 1024, 14 * 1024, 16 * 1024)
NAMES = tuple(f"direct/{mask}" for mask in range(8)) + ("winograd",)


def ticks(amount, rate):
    return (amount + rate - 1) // rate


def late_output(weights, rows, widths, exponent):
    output = []
    for channel in weights:
        value = 0
        for w, x, width in zip(channel, rows, widths, strict=True):
            if width:
                for start in range(0, len(x), width):
                    stop = start + width
                    fragment = sum(a * b for a, b in zip(w[start:stop], x[start:stop], strict=True))
                    value = round_binary(value + fragment, exponent, 24, -149)
        output.append(value)
    return output


def decode(raw, row_encoding, selected):
    common = max((header for flag, (_, header, _) in zip(selected, row_encoding, strict=True) if flag), default=0)
    return (
        tuple(tuple(x << (common - header) for x in code) if flag else tuple(x << common for x in row)
              for row, (code, header, _), flag in zip(raw, row_encoding, selected, strict=True)),
        common,
    )


def quality(raw, weights, weight_scale):
    magnitude = max(1, max(abs(value) for value in chain.from_iterable(raw)))
    exponent = -(weight_scale + magnitude.bit_length())
    denominator = magnitude << weight_scale
    ref = output_pair(weights["direct"], raw, WIDTH // 2, exponent)
    reference = receive(ref, denominator)
    packets = spans(len(raw[0]))
    encoded = encode(raw, packets)
    results = {}
    for mask in range(8):
        selected = (
            False, *(bool(mask & (1 << index)) for index in range(3)),
        )
        rows, shift = decode(raw, encoded, selected)
        widths = (0, *(WIDTH if flag else WIDTH // 2 for flag in selected[1:]))
        late = late_output(weights["direct"][1], rows, widths, exponent - shift)
        if mask == 0:
            assert late == ref[1]
        received = receive(([value << shift for value in ref[0]], late), denominator << shift)
        results[f"direct/{mask}"] = [relative(received, reference, d) for d in DIVISORS]

    planes = transform(INPUT, raw)
    rows, shift = decode(planes, encode(planes, packets), (False, True, True, True))
    late = late_output(weights["winograd"][1], rows, (0, WIDTH, WIDTH, WIDTH), exponent - shift)
    received = receive(([value << shift for value in ref[0]], late), denominator << shift)
    results["winograd"] = [relative(received, reference, d) for d in DIVISORS]
    return results


def service(name, early, lanes):
    wide = 2 * lanes
    packed = lanes + 4 * (lanes // WIDTH)
    live = peak = 2 * wide
    local = ticks(wide, 32)  # Landing of the fourth frame.
    operators = 0
    steps = 0

    def alloc(size):
        nonlocal live, peak
        live += size
        peak = max(peak, live)

    def convert(mask):
        nonlocal live, local, operators
        for index in range(3):
            if mask & (1 << index):
                alloc(packed)
                live -= wide
                local += ticks(wide, 32) + ticks(packed, 32)
                operators += lanes

    if name.startswith("direct"):
        mask = int(name.split("/")[1])
        if early:
            convert(mask & 3)
        cut = live
        alloc(wide)
        convert(mask & (4 if early else 7))
        count = mask.bit_count()
        assert live == count * packed + (3 - count) * wide
        steps = (count + 2 * (3 - count)) * (lanes // WIDTH)
        local += count * ticks(packed, 32) + (3 - count) * ticks(wide, 32)
    else:
        def shared_planes():
            nonlocal live, local, operators
            alloc(packed)
            alloc(packed)
            live -= wide  # c no longer participates in preparation.
            local += 2 * ticks(wide, 32) + 2 * ticks(packed, 32)
            operators += 4 * lanes

        if early:
            shared_planes()
        cut = live
        alloc(wide)
        if not early:
            shared_planes()
        alloc(packed)
        live -= 2 * wide  # b and d have now fed the last plane.
        local += 2 * ticks(wide, 32) + 4 * ticks(packed, 32)
        operators += 2 * lanes
        assert live == 3 * packed
        steps = 3 * (lanes // WIDTH)
    return dict(cut=cut, peak=peak, issue=steps, local=local,
                preparation=ticks(operators, 128), serial=local + steps + ticks(operators, 128))


def nearest_rank(grid, scale, value):
    high = bisect_left(grid, -(-value // scale))
    choices = (index for index in (high - 1, high) if 0 <= index < len(grid))
    return min(choices, key=lambda index: (abs(grid[index] * scale - value), index))


def lossless_history(raw, source_shift, grid):
    """E4M3 plus signed BF16-ordinal correction, or exact raw alias."""
    packets = spans(len(raw[0]))
    encoded = encode(raw[1:3], packets)
    sizes = []
    restored = []
    # The canonical BF16 grid is expressed in the global lattice, not
    # the per-window integer unit. Subnormal representables stay indexed.
    for frame, (converted, common, _) in zip(raw[1:3], encoded, strict=True):
        scale = 1 << common
        for start, stop in packets:
            counts = [0] * 16
            for value, code in zip(frame[start:stop], converted[start:stop], strict=True):
                target = value << source_shift
                exact = bisect_left(grid, target)
                assert grid[exact] == target
                predicted = nearest_rank(grid, scale, code << source_shift)
                delta = exact - predicted
                # Supervised exact reconstruction only needs the stored
                # packet bits and an addressed escape value when out of range.
                mapped = 2 * abs(delta) - int(delta < 0)
                recovered = predicted + (mapped // 2 if not mapped & 1 else -(mapped + 1) // 2)
                assert grid[recovered] == target
                counts[min(15, mapped.bit_length())] += 1
            size = stop - start
            # Header: one common bit width, one format selector outside
            # the payload, and the per-packet 4-byte E4M3 scale.
            best = 2 * size
            covered = size
            for width in reversed(range(15)):
                covered -= counts[width + 1]
                narrow = size + 4 + 1 + ticks(size, 8)
                narrow += ticks(covered * width, 8) + 2 * (size - covered)
                best = min(best, narrow)
            sizes.append(best + 2)  # Common address/format metadata, including raw aliases.
            restored.append(best < 2 * size)
    raw_packet = 2 * WIDTH
    live = peak = 2 * len(raw[0]) * 2
    for size, recode in sorted(zip(sizes, restored, strict=True)):
        if recode:
            peak = max(peak, live + size)
        live += size - raw_packet
        peak = max(peak, live)
    cut = live
    live += 2 * len(raw[3])
    peak = max(peak, live)
    for size, recode in zip(sizes, restored, strict=True):
        if recode:
            peak = max(peak, live + raw_packet)
        live -= size
    assert live == 2 * len(raw[3])
    return dict(cut=cut, peak=peak, raw_packets=len(sizes) - sum(restored), records=sizes)


def examine(cases, profiles):
    outcomes = {}
    for cap in CAPS:
        for index, divisor in enumerate(DIVISORS):
            ranked = sorted(
                (resource["serial"], name, early)
                for name, modes in profiles.items() for early, resource in modes.items()
                if resource["peak"] <= cap
            )
            opt = []
            directs = []
            for row in cases:
                valid = [item for item in ranked if row["quality"][item[1]][index] is True]
                direct = [item for item in valid if item[1] != "winograd"]
                opt.append(valid[0] if valid else None)
                directs.append(direct[0] if direct else None)
            static = [item for item in ranked if all(row["quality"][item[1]][index] is True for row in cases)]
            outcomes[f"{cap}/{divisor}"] = dict(
                coverage=sum(item is not None for item in opt),
                direct_coverage=sum(item is not None for item in directs),
                winograd_wins=sum(item is not None and item[1] == "winograd" and (d is None or item[0] < d[0])
                                  for item, d in zip(opt, directs, strict=True)),
                oracle_sum=sum(item[0] for item in opt) if all(opt) else None,
                direct_sum=sum(item[0] for item in directs) if all(directs) else None,
                fixed=static[0] if static else None,
                chosen=opt,
            )
    return outcomes


def controls():
    assert nearest_rank((-8, -4, 0, 4, 8), 4, 15) == 3
    wide = service("direct/0", True, 2304)
    packed = service("direct/7", True, 2304)
    winograd = service("winograd", True, 2304)
    assert (wide["issue"], packed["issue"], winograd["issue"]) == (54, 27, 27)
    assert (wide["cut"], packed["cut"], winograd["cut"]) == (9216, 4680, 9288)
    assert service("winograd", False, 2304)["peak"] >= winograd["peak"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls()
    grid = native_grid(0)
    cases = [dict(identity=info, quality=quality(raw, weights, scale),
                  reversible=lossless_history(raw, info["shift"], grid))
             for info, raw, weights, scale in captured_cases()]
    assert len(cases) == 12
    profiles = {name: {policy: service(name, policy == "early", 2304) for policy in ("early", "late")}
                for name in NAMES}
    outcomes = examine(cases, profiles)
    counts = {name: [sum(row["quality"][name][i] is True for row in cases)
                     for i in range(len(DIVISORS))] for name in NAMES}
    result = dict(admission=counts, cases=cases, profiles=profiles, outcomes=outcomes)
    print("ADMISSION", json.dumps(counts, sort_keys=True), flush=True)
    print("PROFILES", json.dumps(profiles, sort_keys=True), flush=True)
    print("REVERSIBLE", json.dumps([row["reversible"] for row in cases], sort_keys=True), flush=True)
    print("CAPS", json.dumps(outcomes, sort_keys=True), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    serialized = json.dumps(result, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(serialized, mtime=0))


if __name__ == "__main__":
    main()
