"""Streaming reference for a 3x3 W8A4 activation interface.

Records are packed bytes. The iterator emits the scale and the nine signed
vectors of one implicit matrix row in tap order. The caller must consume
each packet before advancing. The capacity model counts the machine data,
not the Python interpreter, verification harness or a source held for reuse.
"""

CHANNELS = 128
PACKET = 81
FLOOR = 6  # units of 2**-133 for a BF16 value at the smallest scale 2**-127


def units(bits):
    """Finite BF16 word to exact signed units of the least subnormal."""
    exponent = bits >> 7 & 255
    fraction = bits & 127
    if not 0 <= bits < 65536 or exponent == 255:
        raise ValueError(bits)
    magnitude = ((128 + fraction) << (exponent - 1)) if exponent else fraction
    return -magnitude if bits >> 15 else magnitude


def shift_for(peak):
    shift = max(FLOOR, peak.bit_length() - 3)
    return shift + (peak > (7 << shift))


def nearest(x, shift):
    """Integer rounding, including negative ties."""
    floor = x >> shift
    twice = (x - (floor << shift)) << 1
    step = 1 << shift
    return floor + (twice > step or (twice == step and floor & 1))


def lane(x, shift):
    n = nearest(x, shift)
    if not n:
        return 0
    special = (abs(n) & -abs(n)).bit_length()
    upper = nearest(x, shift + special) - (n >> special)
    return ((n & 15) << 1) | upper


def answer(code, distance):
    n = (code >> 1) - (16 if code & 16 else 0)
    if distance >= 4 or not n:
        return 0
    if distance and abs(n) & -abs(n) == 1 << (distance - 1):
        return (n >> distance) + (code & 1)
    return nearest(n, distance)


def pack(words):
    if len(words) != CHANNELS:
        raise ValueError("one whole spatial site per visit")
    shift = shift_for(max(abs(units(word)) for word in words))
    payload = sum(lane(units(word), shift) << (5 * i) for i, word in enumerate(words))
    return bytes([shift - FLOOR]) + payload.to_bytes(PACKET - 1, "little")


def unpack(record, exponent):
    bits = int.from_bytes(record[1:], "little")
    distance = exponent + 127 - record[0]
    if distance < 0:
        raise ValueError("a finer scale would invalidate the record")
    return bytes(answer((bits >> (5 * i)) & 31, distance) & 255 for i in range(CHANNELS))


def ready(at, size):
    """All centers whose last required coordinate equals at."""
    if at > 0:
        yield at - 1
    if at == size - 1:
        yield at


def rows(height, width, read, *, split=None, keep=0, spill=None):
    """Emit (row, column, exponent, taps) for one or two output stripes.

    read(y, x) returns a sequence of 128 BF16 words after SiLU.
    The second sweep reverses row order. Its first keep rows reuse both
    seam columns. For the remaining halo either replay the producer
    or pass an explicit push_pair/pop store to keep a one-visit source.
    """
    if min(height, width) < 1 or not 0 <= keep <= height:
        raise ValueError("invalid shape or retention depth")
    if split is None:
        if keep or spill is not None:
            raise ValueError("no second stripe")
        passes = [(0, width)]
    elif 1 <= split < width:
        passes = [(0, split), (split, width)]
    else:
        raise ValueError("empty stripe")
    seam = [None] * (2 * keep)
    zero = bytes(PACKET)
    for reverse, (left, right) in enumerate(passes):
        start, stop = max(0, left - 1), min(width, right + 1)
        pitch = stop - start
        capacity = 2 * pitch + 3
        ring = [None] * capacity

        def site(r, c):
            if 0 <= r < height and 0 <= c < width:
                return ring[(r * pitch + c - start) % capacity]
            return zero

        for t in range(height):
            y = height - 1 - t if reverse else t
            for x in range(start, stop):
                edge = split is not None and x in (split - 1, split)
                save = edge and y >= height - keep
                if save:
                    slot = 2 * (height - 1 - y) + x - split + 1
                if reverse and save:
                    rec = seam[slot]
                elif reverse and edge and spill is not None:
                    rec = spill.pop()
                else:
                    rec = pack(read(y, x))
                    if save:
                        seam[slot] = rec
                    elif edge and spill is not None:
                        if x == split - 1:
                            first = rec
                        else:
                            spill.push_pair(first, rec)
                ring[(t * pitch + x - start) % capacity] = rec
                for r in ready(t, height):
                    for c in ready(x, width):
                        if not left <= c < right:
                            continue
                        dr = -1 if reverse else 1
                        taps = tuple(site(r + dy * dr, c + dx)
                                     for dy in (-1, 0, 1) for dx in (-1, 0, 1))
                        e = max(b[0] for b in taps) - 127
                        yield (height - 1 - r if reverse else r), c, e, (
                            unpack(tap, e) for tap in taps
                        )
        del ring
