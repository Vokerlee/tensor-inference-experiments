"""Screen one fixed E8M0 context on previously audited GLUMBConv storage."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile

from whole_receiver_data import npy


PARENT = Path("reports/statistics/2026-12-09-glu-storage-residency")
ROWS = 16
GROUPS = 45
RADII = (16, 32, 64)
FIELD_MIN = -127
FIELD_MAX = 127
E4M3_MAX = 448
SIGNED_ABS = bytes(abs(i if i < 128 else i - 256) for i in range(256))


def array(source, name, dtype, shape, item_size):
    header, data = npy(source.read(name + ".npy"))
    assert header == dict(descr=dtype, fortran_order=False, shape=shape)
    length = item_size
    for extent in shape:
        length *= extent
    assert len(data) == length
    return data


@cache
def covering_exponent(twice_maximum, step):
    """Use a covering E4M3 scale; keep a zero endpoint at the field floor."""
    if twice_maximum == 0:
        return FIELD_MIN
    denominator = 2 * E4M3_MAX
    guess = twice_maximum.bit_length() - denominator.bit_length()
    if guess < 0:
        rounded = guess + (twice_maximum << -guess > denominator)
    else:
        rounded = guess + (twice_maximum > denominator << guess)
    result = max(FIELD_MIN, step + rounded)

    # Independent exact check of the binary boundary and lower clamp.
    ratio = Fraction(twice_maximum, denominator) * Fraction(2) ** step
    assert ratio <= Fraction(2) ** result
    assert result == FIELD_MIN or Fraction(2) ** (result - 1) < ratio
    return result


def shift_status(lo, hi, radius):
    lower = FIELD_MIN + radius
    upper = FIELD_MAX - radius
    if lower <= lo and hi <= upper:
        return "certified"
    if hi < lower or lo > upper:
        return "must_exceed_at_some_endpoint"
    return "ambiguous"


def process(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as source:
        codes = array(source, "codes8", "|u1", (GROUPS, ROWS, 64), 1)
        scales = array(source, "exponents8", "<i2", (GROUPS, ROWS), 2)
    magnitudes = codes.translate(SIGNED_ABS)
    rows = [[] for _ in range(ROWS)]
    zero_parents = unresolved_zero_halves = 0

    for index, (step,) in enumerate(struct.iter_unpack("<h", scales)):
        first = index * 64
        halves = max(magnitudes[first:first + 32]), max(magnitudes[first + 32:first + 64])
        maximum = max(halves)
        assert maximum == 0 or 64 <= maximum <= 127
        if maximum == 0:
            # The audited covering rule implies max(source) > 63.5 steps
            # for a nonzero parent. All zero codes imply a zero parent.
            assert step == 0
            zero_parents += 1
            continue
        row = rows[index % ROWS]
        for half in halves:
            unresolved_zero_halves += half == 0
            lo = covering_exponent(max(0, 2 * half - 1), step)
            hi = covering_exponent(min(254, 2 * half + 1), step)
            assert lo <= hi
            row.append((lo, hi))
    return rows, zero_parents, unresolved_zero_halves


def run(root):
    directory = root / PARENT
    manifest = json.loads((directory / "manifest.json").read_text())
    entries = manifest["derived_arrays"]
    assert len(entries) == 56
    assert {str(p.relative_to(directory)) for p in (directory / "derived").glob("*.npz")} == set(entries)
    layers = []
    half_counts = {r: Counter() for r in RADII}
    row_counts = {r: Counter() for r in RADII}
    zero_parents = unresolved_zero_halves = ambiguous_exponents = 0
    worst_lo, worst_hi = FIELD_MAX, FIELD_MIN
    active_half_blocks = 0
    histogram = Counter()

    for relative, expected in sorted(entries.items()):
        blob = (directory / relative).read_bytes()
        assert sha256(blob).hexdigest() == expected, relative
        rows, zeros, unresolved = process(blob)
        zero_parents += zeros
        unresolved_zero_halves += unresolved
        blocks = [bounds for row in rows for bounds in row]
        assert len(blocks) + 2 * zeros == ROWS * GROUPS * 2 and blocks
        lo = min(a for a, _ in blocks)
        hi = max(b for _, b in blocks)
        worst_lo, worst_hi = min(lo, worst_lo), max(hi, worst_hi)
        active_half_blocks += len(blocks)
        ambiguous_exponents += sum(a != b for a, b in blocks)
        histogram.update(blocks)
        layers.append(dict(case=Path(relative).stem, global_envelope=[lo, hi],
                           known_zero_parents=zeros, possible_zero_halves=unresolved))
        for radius in RADII:
            for row in rows:
                statuses = [shift_status(a, b, radius) for a, b in row]
                half_counts[radius].update(statuses)
                if "must_exceed_at_some_endpoint" in statuses:
                    row_counts[radius]["must_exceed_at_some_endpoint"] += 1
                elif "ambiguous" in statuses:
                    row_counts[radius]["ambiguous"] += 1
                else:
                    row_counts[radius]["certified"] += 1

    assert active_half_blocks + 2 * zero_parents == len(entries) * ROWS * GROUPS * 2
    assert all(sum(count.values()) == len(entries) * ROWS for count in row_counts.values())
    assert all(sum(count.values()) == active_half_blocks for count in half_counts.values())
    return dict(cases=len(entries), rows=len(entries) * ROWS, active_half_blocks=active_half_blocks,
                known_zero_parents=zero_parents, unresolved_zero_halves=unresolved_zero_halves,
                ambiguous_exponents=ambiguous_exponents, global_e4m3_envelope=[worst_lo, worst_hi],
                shared_context_shift_interval=[worst_hi - FIELD_MAX, worst_lo - FIELD_MIN],
                half_block_tests=half_counts, row_tests=row_counts,
                half_block_interval_histogram=[(a, b, n) for (a, b), n in sorted(histogram.items())],
                per_case=layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.root), indent=2) + "\n")


if __name__ == "__main__":
    main()
