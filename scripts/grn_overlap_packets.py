"""Lossless packets at the overlap of two matrix sweeps.

The receiver consumes exactly the same activation codes in each comparison.
It does not choose the packet, the sweep order or the memory limit.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from grn_precision_crossover import SOURCES, WEIGHTS, bf16, manifest, read_arrays


ROWS = 3136
LANES = 128
RAW = LANES + 2
FREE = 41 * 65536 - ROWS * (192 + 192 + 384)
COPY_FRAMES = 128
SECTOR = 2048


def code(x):
    """Signed codes and dyadic scales, one pair per 128-lane row."""
    peak = np.abs(x).max(axis=-1, keepdims=True)
    exp = np.ceil(np.log2(np.where(peak == 0, 1, peak / 127)))
    assert np.all((-128 <= exp) & (exp <= 127))
    values = np.rint(x / np.exp2(exp))
    assert np.all(np.abs(values) <= 127)
    return values.astype(np.int8), exp.astype(np.int8)


def lengths(values):
    """Candidate b low planes, exception mask and the remaining high bits."""
    wide = values.astype(np.int16)
    zigzag = (wide << 1) ^ (wide >> 15)
    widths = np.arange(8)
    counts = (zigzag[..., None] >= 2 ** widths).sum(axis=-2)
    bits = LANES * (widths + 1) + counts * (8 - widths)
    return zigzag.astype(np.uint8), 2 + 2 * ((bits + 15) // 16)


def encode(row, exp, sizes):
    b = int(sizes.argmin())
    if sizes[b] >= RAW:
        return struct.pack("bB", exp, 8) + row.tobytes()
    high = row >> b
    mask = high != 0
    low_bits = row[:, None] >> np.arange(b)
    high_bits = high[mask, None] >> np.arange(8 - b)
    bits = np.concatenate((low_bits.ravel() & 1, mask, high_bits.ravel() & 1))
    body = np.packbits(bits, bitorder="little").tobytes()
    return struct.pack("bB", exp, b) + body + bytes(len(body) % 2)


def decode(stream, start):
    """Read sequentially without using any encoder offsets or sizes."""
    exp, b = struct.unpack_from("bB", stream, start)
    assert 0 <= b <= 8
    pos = start + 2
    lows = int.from_bytes(stream[pos:pos + 16 * b], "little")
    pos += 16 * b
    mask = 0
    if b < 8:
        mask = int.from_bytes(stream[pos:pos + 16], "little")
        pos += 16
    end = pos + 2 * ((mask.bit_count() * (8 - b) + 15) // 16)
    assert end <= len(stream)
    highs = int.from_bytes(stream[pos:end], "little")
    decoded = []
    for _ in range(LANES):
        symbol = lows & ((1 << b) - 1)
        lows >>= b
        if mask & 1:
            symbol |= (highs & ((1 << (8 - b)) - 1)) << b
            highs >>= 8 - b
        mask >>= 1
        decoded.append((symbol >> 1) ^ -(symbol & 1))
    assert not (highs or lows or mask)
    return end, exp, decoded


def reconstruct(values, exponents):
    mapped, sizes = lengths(values)
    stream = bytearray()
    occupied = []
    modes = [0] * 9
    for row, exp, choices in zip(mapped, exponents[:, 0], sizes, strict=True):
        packet = encode(row, int(exp), choices)
        assert len(packet) == min(RAW, choices.min())
        occupied.append(len(packet))
        modes[packet[1]] += 1
        stream.extend(packet)
    recovered = np.empty_like(values)
    scales = np.empty_like(exponents)
    pos = 0
    for i in range(len(values)):
        pos, scales[i, 0], recovered[i] = decode(stream, pos)
    assert pos == len(stream)
    assert recovered.tobytes() == values.tobytes()
    assert scales.tobytes() == exponents.tobytes()
    return recovered, scales, np.asarray(occupied), modes, sha256(stream).hexdigest()


def pressure(occupied):
    """Last 128 rows can stay raw and move during the change to projection."""
    prefix = int(occupied[:-COPY_FRAMES].sum())
    switched = max(0, (prefix - FREE + SECTOR - 1) // SECTOR)
    # Even perfect knowledge cannot move more than 130 bytes per frame.
    ideal = max(0, int(occupied.sum()) - RAW * (COPY_FRAMES + 55) - FREE)
    return dict(packed=int(occupied.sum()), prefix=prefix, sectors=switched,
                minimum_bytes_at_55_extra=ideal,
                fits_no_copies=bool(occupied.sum() <= FREE),
                fixed_at_floor=prefix <= FREE)


def project(x, gamma, beta, weights):
    norm = np.linalg.norm(x, axis=0)
    normalized = x * (1 + gamma * norm / (norm.mean() + 1e-6)) + beta
    total = np.zeros((ROWS, 96), np.float32)
    for start in range(0, 384, LANES):
        part = slice(start, start + LANES)
        total += normalized[:, part] @ weights[part]
    assert np.isfinite(total).all()
    return total


def evaluate(layer, source, prepared):
    assert source["eps"] == 1e-6
    x, gamma, beta = read_arrays(SOURCES, source, ["source", "gamma", "beta"])
    w, steps = read_arrays(WEIGHTS, prepared, ["fixed_codes", "fixed_steps"])
    assert w.shape[0] == 96 and not w.reshape(96, -1)[:, 384:].any()
    weights = (w * steps[..., None]).reshape(96, -1)[:, :384].T
    inputs = (gamma.reshape(384), beta.reshape(384), weights)
    assert all(t.dtype == np.float32 for t in inputs)
    x = bf16(x.reshape(ROWS, 384)).astype(np.float32)
    q, exp = code(x.reshape(ROWS, 3, LANES))
    plain = (q * np.exp2(exp.astype(np.float32))).reshape(x.shape)
    restored = plain.copy()
    panels = []
    for panel in range(3):
        values, powers, occupied, modes, digest = reconstruct(q[:, panel], exp[:, panel])
        restored.reshape(q.shape)[:, panel] = values * np.exp2(powers.astype(np.float32))
        panels.append(dict(panel=panel + 1, modes=modes, stream=digest,
                           control=pressure(occupied)))
    reference = project(x, *inputs)
    dense = project(plain, *inputs)
    packed = project(restored, *inputs)
    assert dense.tobytes() == packed.tobytes()
    assert plain.tobytes() == restored.tobytes()
    relative = np.linalg.norm(dense - reference) / np.linalg.norm(reference)
    return dict(layer=layer, panels=panels, dense_receiver=sha256(dense.tobytes()).hexdigest(),
                relative_to_bf16_input=float(relative), main=panels[1]["control"])


def run():
    source, source_hash = manifest(SOURCES)
    prepared, weights_hash = manifest(WEIGHTS)
    jobs = sorted(k for k in source if k.startswith("stages.0."))
    assert len(jobs) == 3 and FREE == 278528
    cases = [evaluate(name, source[name], prepared[name]) for name in jobs]
    baseline = pressure(np.full(ROWS, RAW))
    assert baseline["sectors"] == 55
    return dict(numpy=np.__version__, sources=source_hash, weights=weights_hash,
                free=FREE, baseline=baseline, cases=cases)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    result = run()
    out.mkdir(exist_ok=True, parents=True)
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for item in result["cases"]:
        print(item["layer"], item["main"])
