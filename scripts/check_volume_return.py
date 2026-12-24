"""Finite schedule for an exact 3-D convolution on a two-update result store.

This is a conditional service contract, not measured silicon timing. The
group schedule resets after draining all outputs. The shared backing port
transfers one aligned 256-byte word per frame in either direction.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import random

from inverse_fanout import inverse_columns, matvec, tensor_rows
from narrow_filtering import BT, G, digits, direct, grid, tensor_transform


WORDS = ((0, 0, 0), (0, 2, 2), (1, 0, 3), (2, 3, 0),
         (1, 2, 1), (2, 1, 2), (3, 3, 3), (3, 1, 1))
ENCODER = tensor_rows(WORDS)
ROUTES = [matvec(ENCODER, col) for col in inverse_columns()]
N = 512
SLOT_BYTES = 512
BUS = 256
MIB = 1024 ** 2
MASK = (1 << 32) - 1
DELAY = 384


def signed(word):
    return ((word + 2 ** 31) & MASK) - 2 ** 31


def decode(r):
    """Ten dependency steps with no more than two lane-wise adds per step."""
    s, t = r[5] + r[3], r[2] + r[4]
    a, b = s - t, r[1] - r[0]
    x3, c = a - r[0], r[6] - r[0]
    x7, d = x3 - r[7], b - x3
    x4, e = t - x7, c + r[2]
    x5, f = x4 - r[2], e - r[7]
    x6, h = f + d, r[0] + x4
    j = h - r[3]
    x2 = j - x6
    x1 = d - x2
    return list(map(signed, [r[0], x1, x2, x3, x4, x5, x6, x7]))


def arithmetic():
    for i, col in enumerate(zip(*ENCODER)):
        assert decode(col) == [int(i == j) for j in range(8)]
    for route, spatial in zip(ROUTES, inverse_columns(), strict=True):
        assert decode(route) == spatial
    rng = random.Random(24122026)
    peaks = []
    draws = (lambda p: 127, lambda p: (-1) ** sum(p) * 127,
             lambda p: rng.choice((-127, 127)), lambda p: rng.randint(-127, 127))
    for draw in draws:
        x = [{p: draw(p) for p in grid(4, 3)} for _ in range(256)]
        w = [{p: draw(p) for p in grid(3, 3)} for _ in range(256)]
        inputs = [tensor_transform(v, 3, BT) for v in x]
        weights = [tensor_transform(v, 3, G) for v in w]
        bank = [0] * 8
        wide = [0] * 8
        peak = 0
        for p, route in zip(grid(4, 3), ROUTES, strict=True):
            low, high, _ = digits([v[p] for v in inputs])
            y = [sum(a * b[p] for a, b in zip(row, weights)) for row in (low, high)]
            result = y[0] + 64 * y[1]
            assert all(abs(v) < 2 ** 31 for v in y + [result])
            for i, sign in enumerate(route):
                wide[i] += sign * result
                bank[i] = signed(bank[i] + sign * result)
                peak = max(peak, abs(wide[i]))
        received = decode(bank)
        target = direct(x, w, 3)
        assert received == [8 * value for value in target.values()]
        peaks.append(peak)
    assert max(peaks) >= 2 ** 32
    return peaks


def producer():
    """Follow a three-buffer rotation and prove every input and digit is served."""
    occupied = bytearray(64 + 192 * N + 128)
    access = [set() for _ in range(3)]
    stream = set()
    for tile in range(N):
        base = 192 * tile
        scratch = access[tile % 3]
        for j in range(384):
            assert base + j not in scratch
            scratch.add(base + j)
        for j in range(64):
            occupied[base + j] += 1
        for offset in range(128):
            occupied[base + 256 + offset] += 1
            plane, digit = divmod(offset, 2)
            stream.add((plane, tile, digit))
    assert max(occupied) == 1 and len(stream) == N * 128
    return len(occupied), stream


def group(stream, contexts, hold=DELAY, latency=DELAY):
    """Issue one plane at a time and retire into eight explicit banks."""
    time = 0
    ready = [0] * contexts
    blocked = 0
    last = -1
    bank_access = Counter()
    read = set()
    for plane, route in enumerate(ROUTES):
        slot = plane % contexts
        if time < ready[slot]:
            blocked += ready[slot] - time
            time = ready[slot]
        time += 256
        destinations = [i for i, value in enumerate(route) if value]
        assert len(destinations) <= 4
        for tile in range(N):
            for digit in (0, 1):
                read.add((plane, tile, digit))
                time += 1
            # At the boundary following the second digit, wait for the raw
            # pipeline, combine for two frames, then update two banks per frame.
            start = time + latency + 2
            assert start >= last
            for stage in range(2):
                active = destinations[2 * stage:2 * stage + 2]
                assert len(set(active)) == len(active)
                for address in active:
                    bank_access[address, tile] += 1
            last = start + 2
        ready[slot] = time + hold
    assert len(bank_access) == 8 * N and set(bank_access.values()) == {27}
    assert read == stream
    # Double-buffer the decoded rows. Four read frames and ten decode
    # steps fit beside the preceding sixteen-frame result transfer.
    emitted = 0
    registers = [0, 0]
    for tile in range(N):
        begin = last + tile * 16
        slot = tile % 2
        assert registers[slot] <= begin
        bus_start = begin + 14
        assert bus_start >= emitted
        emitted = bus_start + 16
        registers[slot] = emitted
    return dict(last_issue=time, last_update=last, finished=emitted,
                blocked=blocked, updates=sum(bank_access.values()))


def ordinary_queue():
    """Serve the conventional spatial destinations at an unchanged input rate."""
    sets = {i: [j for j, v in enumerate(col) if v]
            for i, col in enumerate(inverse_columns())}
    heavy = [p for p, v in sets.items() if len(v) == 8]
    light = [p for p, v in sets.items() if len(v) <= 2]
    middle = [p for p, v in sets.items() if len(v) == 4]
    history = Counter()
    pending = []
    peak = 0

    def serve(plane, tile, phase):
        nonlocal peak
        row = sets[plane]
        if len(row) == 8:
            if phase == 0:
                pending.append([plane, tile, 0])
        else:
            writes = row[phase * 2:phase * 2 + 2]
            if writes:
                for bank in writes:
                    history[bank, tile] += 1
                return
        if pending:
            p, index, begin = pending[0]
            for bank in sets[p][begin:begin + 2]:
                history[bank, index] += 1
            pending[0][2] += 2
            if pending[0][2] == 8:
                pending.pop(0)
        peak = max(peak, len(pending))

    def apply(plane):
        for tile in range(N):
            serve(plane, tile, 0)
            serve(plane, tile, 1)

    for plane in heavy:
        apply(plane)
        assert len(pending) == N // 2
        apply(light.pop())
        apply(light.pop())
        assert not pending
    for plane in light + middle:
        apply(plane)
    assert len(history) == N * 8 and set(history.values()) == {27}
    assert peak == N // 2 + 1
    return dict(slots_including_current=peak, queue_bytes=N // 2 * SLOT_BYTES)


def run():
    prep, stream = producer()
    one = group(stream, 1)
    two = group(stream, 2)
    assert two["last_issue"] == 81920 and one["blocked"] == 63 * DELAY
    direct = 3 * 4 * (3 * 32 - 2) ** 2
    cases = []
    for outputs in (2, 8):
        resident = 6 * 32 * 32 * 256 + N * 128 * BUS
        resident += outputs * 64 * 256 * 128 * 2 + (outputs - 1) * 8 * N * SLOT_BYTES
        assert resident <= 64 * MIB
        assert 8 * N * SLOT_BYTES == 2 * MIB
        assert 3 * 2 * 64 * 512 + 2 * 65536 + 257 * SLOT_BYTES < 2 * MIB
        cases.append(dict(outputs=outputs, peak_reserved=resident,
                          one=prep + outputs * one["finished"],
                          two=prep + outputs * two["finished"],
                          direct_free=outputs * direct, direct_cold=outputs * (direct + 27 * 128)))
    assert cases[0]["two"] > cases[0]["direct_cold"]
    assert cases[1]["two"] < cases[1]["direct_free"] < cases[1]["one"]
    return dict(prep=prep, one=one, two=two, cases=cases, ordinary=ordinary_queue(),
                raw_encoded_peaks=arithmetic())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    result = run()
    print(result)
    path.write_text(json.dumps(result, indent=2) + "\n")
