"""Reversible storage and adversarial scale envelopes from archived GLUMBConv operands."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile

from check_mx_archive_headroom import PARENT, ROWS, GROUPS, array
from e2m1_record import ZERO, boundary, decode, encode, header


# Twice the eight nonnegative E2M1 magnitudes, ordered by bit pattern.
LEVELS = (0, 1, 2, 3, 4, 6, 8, 12)


def exponent(twice_max, step):
    if not twice_max:
        return 0
    return max(-127, min(127, step + twice_max.bit_length() - 4))


@cache
def digit(code, shift):
    """Integer nearest-even mapping of the reconstructed dyadic value."""
    value = abs(code) << max(shift + 1, 0)
    grid = 1 << max(-shift - 1, 0)
    slot = min(range(8), key=lambda i: (abs(value - LEVELS[i] * grid), i % 2))
    return ZERO + (-slot if code < 0 else slot)


def blocks(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as source:
        codes = array(source, "codes8", "|u1", (GROUPS, ROWS, 64), 1)
        scales = array(source, "exponents8", "<i2", (GROUPS, ROWS), 2)
    result = [[] for _ in range(ROWS)]
    for index, (step,) in enumerate(struct.iter_unpack("<h", scales)):
        parent = struct.unpack_from("64b", codes, index * 64)
        peak = max(map(abs, parent))
        assert not peak or 64 <= peak <= 127
        for half in (parent[:32], parent[32:]):
            maximum = max(map(abs, half))
            choice = exponent(2 * maximum, step)
            if maximum:
                low = exponent(2 * maximum - 1, step)
                high = exponent(min(254, 2 * maximum + 1), step)
            elif peak:
                low, high = -127, 127
            else:
                low = high = 0
            assert low <= choice <= high
            digits = tuple(digit(value, step - choice) for value in half)
            result[index % ROWS].append((choice, digits, low, high))
    return result


def layouts(rows):
    flat = [item for row in rows for item in row]
    yield "channel_stream", flat
    yield "sample_stream", [item for group in zip(*rows) for item in group]


def record(quartet):
    scales = tuple(b[0] + 127 for b in quartet)
    digits = tuple(x for b in quartet for x in b[1])
    packet = encode(scales, digits)
    assert decode(packet) == (scales, digits)
    fixed = encode(scales, digits, fixed=True)
    assert decode(fixed, fixed=True) == (scales, digits)
    spill = header(scales) is None
    assert sum(width for _, width in packet) == 512 + 27 * spill
    assert sum(width for _, width in fixed) == 533
    lower = [b[2] for b in quartet]
    upper = [b[3] for b in quartet]
    always = all(upper[i] - lower[j] <= 1
                 for i in range(4) for j in range(4) if i != j)
    never = max(lower) - min(upper) > 1
    assert not (never and not spill or always and spill)
    status = "certain_fit" if always else "certain_spill" if never else "unresolved"
    return spill, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    facts = boundary()
    entries = json.loads((PARENT / "manifest.json").read_text())["derived_arrays"]
    assert len(entries) == 56
    totals = {}
    detail = {}
    for relative, expected in sorted(entries.items()):
        blob = (PARENT / relative).read_bytes()
        assert sha256(blob).hexdigest() == expected
        rows = blocks(blob)
        case = {}
        for name, stream in layouts(rows):
            counts = Counter()
            assert len(stream) == ROWS * GROUPS * 2
            for i in range(0, len(stream), 4):
                spill, status = record(stream[i:i + 4])
                counts["packets"] += 1
                counts["reconstructed_spill"] += int(spill)
                counts[status] += 1
            counts["adaptive_bits"] = 512 * counts["packets"] + 27 * counts["reconstructed_spill"]
            counts["fixed_bits"] = 533 * counts["packets"]
            counts["ordinary_bits"] = 544 * counts["packets"]
            counts["packages_needing_side_data"] = int(counts["reconstructed_spill"] > 0)
            totals.setdefault(name, Counter()).update(counts)
            case[name] = counts
        detail[Path(relative).stem] = case
    out = {"capacities": facts, "layout_totals": totals, "per_package": detail}
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
