"""Verify two feeder schedules for the same post-GLU FP4 operands."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from check_e2m1_record import PARENT, blocks
from check_e2m1_stream import ROOT, anchor, code, parse
from e2m1_record import BITS, decode, encode, rank, unrank


PASSES = 9
ISSUES = 23 * 16
WIDTH = 512
PROTECTED = set(range(180, 187))


def operands(rows):
    return [[(e + 127, digits) for e, digits, _, _ in row] for row in rows]


def reference(data):
    return [row[k:k + 4] for k in range(0, 90, 4) for row in data]


def serialize(fields):
    return "".join(format(x, f"0{width}b") for x, width in fields)


def unpack(bits, root=None):
    fields = []
    pos = 0
    widths = [b for i, b in enumerate(BITS) for _ in range(16 >> i)]
    if root is None:
        widths += [32, 21]
    for width in widths:
        fields.append((int(bits[pos:pos + width], 2), width))
        pos += width
    assert pos == len(bits)
    if root is not None:
        fields.append((root, 32))
    return decode(fields, fixed=root is None)


def fixed_roundtrip(wanted):
    ordered = [item for row in wanted for item in row]
    packets = []
    for i in range(0, len(ordered), 4):
        scales, digits = zip(*ordered[i:i + 4])
        packets.append(serialize(encode(scales, sum(digits, ()), fixed=True)))
    stream = "".join(packets)
    assert len(stream) == 360 * 533
    stream = stream.ljust(375 * WIDTH, "0")
    for d, row in enumerate(wanted):
        packet = d if d < 352 else 352 + (d - 352) // 2
        offset = 0 if d < 352 else 2 * (d % 2)
        scales, digits = unpack(stream[packet * 533:(packet + 1) * 533])
        assert row == [(scales[j], digits[j * 32:(j + 1) * 32])
                       for j in range(offset, offset + len(row))]


def fixed_timing():
    """Forward scan. Only the seven protected raw lines survive for reuse."""
    live = set()
    reads = [(p, line) for p in range(PASSES) for line in range(375)
             if p == 0 or line not in PROTECTED]
    peak = minimum = 0
    for tick in range(15 + PASSES * ISSUES):
        if tick < len(reads):
            p, line = reads[tick]
            live.add((-1 if line in PROTECTED else p, line))
        peak = max(peak, len(live))
        if tick < 15:
            continue
        p, d = divmod(tick - 15, ISSUES)
        packet = d if d < 352 else 352 + (d - 352) // 2
        first = packet * 533 // WIDTH
        end = ((packet + 1) * 533 + WIDTH - 1) // WIDTH
        minimum = max(minimum, end - d - 1)
        for line in range(first, end):
            assert (-1 if line in PROTECTED else p, line) in live
        if d < 352 or d % 2:
            release = (packet + 1) * 533 // WIDTH if d < ISSUES - 1 else 375
            for line in range(first, release):
                if line not in PROTECTED:
                    live.remove((p, line))
    assert len(live) == 7 and minimum == 15
    return {"startup": minimum, "reads": len(reads), "peak_raw_lines": peak,
            "elapsed_slots": 15 + PASSES * ISSUES}


def stream_roundtrip(data, wanted):
    ordered = [item for group in zip(*data) for item in group]
    slots = ["0"] * 4200
    bodies = []
    end = 0
    center = None
    for frame in range(120):
        group = ordered[frame * 12:(frame + 1) * 12]
        scales, digits = zip(*group)
        prefix = ""
        if center is None:
            center = anchor(scales)
            prefix = format(center, "08b")
        word = prefix + "".join(code(e, center) for e in scales)
        start = max(end, 35 * max(0, frame - 1))
        end = start + len(word)
        assert end <= 35 * min(120, frame + 2)
        slots[start:end] = word
        center = anchor(scales)
        parts = [encode((0,) * 4, sum(digits[i:i + 4], ())) for i in (0, 4, 8)]
        low = "".join(serialize(part[:30]) for part in parts)
        roots = rank([part[30][0] for part in parts], ROOT)
        bodies.append(low + format(roots, "061b"))

    memory = [body + "".join(slots[35 * i:35 * (i + 1)])
              for i, body in enumerate(bodies)]
    assert all(len(entry) == 1536 for entry in memory)
    pool = "".join(entry[1501:] for entry in memory)
    received = [[] for _ in range(16)]
    pos = 0
    for frame, entry in enumerate(memory):
        pos = max(pos, 35 * max(0, frame - 1))
        limit = 35 * min(120, frame + 2)
        if frame == 0:
            center = int(pool[:8], 2)
            pos += 8
        stream = iter(pool[pos:limit])
        scales = [parse(stream, center) for _ in range(12)]
        pos = limit - len(list(stream))
        center = anchor(scales)
        roots = unrank(int(entry[1440:1501], 2), ROOT, 3)
        for j, root in enumerate(roots):
            _, digits = unpack(entry[480 * j:480 * (j + 1)], root)
            for lane in range(4):
                x = 4 * j + lane
                row = (frame * 12 + x) % 16
                received[row].append((scales[x], digits[32 * lane:32 * (lane + 1)]))
    assert reference(received) == wanted


def stream_timing():
    # A full frame becomes available with its successor, with no wraparound.
    ready = []
    for d in range(ISSUES):
        panel, row = divmod(d, 16)
        last_group = min(4 * panel + 3, 89)
        last_record = last_group * 4 + row // 4
        ready.append(min(360, 3 * (last_record // 3 + 2)))
    delay = max(t - d - 1 for d, t in enumerate(ready))
    assert delay == 17
    # Track occupied 32-channel groups after complete frame decoding,
    # including simultaneous old/new passes, before the current consumption.
    occupancy = peak = 0
    for tick in range(1, delay + PASSES * ISSUES + 1):
        p, slot = divmod(tick - 1, ISSUES)
        slot += 1
        if p < PASSES and 6 <= slot <= 360 and slot % 3 == 0:
            occupancy += 24 if slot == 360 else 12
        peak = max(peak, occupancy)
        if tick > delay:
            sweep, d = divmod(tick - delay - 1, ISSUES)
            assert tick >= sweep * ISSUES + ready[d]
            occupancy -= 4 if d < 352 else 2
            assert occupancy >= 0
    assert not occupancy
    return {"startup": delay, "reads": 360 * PASSES, "peak_decoded_groups": peak,
            "elapsed_slots": delay + PASSES * ISSUES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    facts = {"fixed": fixed_timing(), "sequential": stream_timing()}
    entries = json.loads((PARENT / "manifest.json").read_text())["derived_arrays"]
    assert len(entries) == 56
    for path, digest in sorted(entries.items()):
        blob = (PARENT / path).read_bytes()
        assert sha256(blob).hexdigest() == digest
        data = operands(blocks(blob))
        wanted = reference(data)
        assert len(wanted) == ISSUES
        fixed_roundtrip(wanted)
        stream_roundtrip(data, wanted)
    facts.update(packages=len(entries), issue_vectors_per_pass=ISSUES,
                 passes=PASSES, fixed_no_retention_lower=15 + 8 * 7)
    args.output.write_text(json.dumps(facts, indent=2) + "\n")


if __name__ == "__main__":
    main()
