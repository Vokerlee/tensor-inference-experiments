"""Compare retained E4M3 with a streaming lossless BF16 reader on Wan and LTX."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from pathlib import Path
import json
import struct
from itertools import product

from conv_lattice_promotion import raw_integer
from dyadic_activation_codebook import E4M3FN
from learned_wan_receiver_admission import ROOT, read_npz
from replay_wan_retained_packets import align, cases
from retained_bf16_packet import (
    LANES, PREFIX, PREFIX_BYTES, RAW_BYTES, decode, e4m3_prefix, encode_prefix,
    nearest, pack,
)


LTX = ROOT / ("reports/statistics/2026-12-02-ltx-causal-projection-risk/"
              "ltx-native-main-projections-20261202")
ALIGNMENT = 32
SLOTS = 2
HEADER = struct.Struct("<hBBB")
RAW_WIDTH = 8


def ltx_rows():
    report = json.loads(gzip.decompress((LTX / "report.json.gz").read_bytes()))
    assert report["status"] == "complete" and report["native_repeat_matches_bytes"]
    calls = [call for call in report["calls"] if call["block"] == 0]
    assert len(calls) == 6
    for call in calls:
        data = (LTX / call["arrays"]).read_bytes()
        assert sha256(data).hexdigest() == call["arrays_sha256"]
        header, payload = read_npz(data, "source_rows")
        width = call["input_shape"][-1]
        assert header["descr"] == "<f4" and header["shape"] == (4, width)
        assert call["source_dtype"] == "torch.bfloat16" and width % LANES == 0
        # The first row is a real projection input, in physical K order.
        values = struct.unpack_from(f"<{width}I", payload)
        assert all(value & 65535 == 0 for value in values)
        packets = tuple(tuple(value >> 16 for value in values[offset:offset + LANES])
                        for offset in range(0, width, LANES))
        yield call["operation"], call["step"], packets


def streaming_record(words, scale):
    """Minimize size over finite exponent windows and interleave lane fields."""
    exponents = [(word >> 7) & 255 for word in words]
    counts = sorted(Counter(exponents).items())
    best = (align(2 + RAW_BYTES, ALIGNMENT), 2 + RAW_BYTES)
    selected = None
    for width in range(RAW_WIDTH):
        for base, _ in counts:
            kept = sum(count for exponent, count in counts if base <= exponent < base + (1 << width))
            bitmap = kept != LANES
            n_bytes = len_size(width, kept, bitmap)
            cost = (align(n_bytes, ALIGNMENT), n_bytes)
            if cost < best:
                best = cost
                selected = (width, base, bitmap)
    if selected is None:
        return struct.pack("<h256H", scale, *words), False
    width, base, bitmap = selected
    mask = 0
    fields = []
    tail = []
    for i, (word, exponent) in enumerate(zip(words, exponents, strict=True)):
        if 0 <= exponent - base < (1 << width):
            fields.append(((exponent - base) << 8) | ((word >> 8) & 128) | (word & 127))
        else:
            mask |= 1 << i
            tail.append(word)
    record = (HEADER.pack(scale, width, base, bitmap)
              + mask.to_bytes(LANES // 8 if bitmap else 0, "little")
              + pack(fields, 8 + width) + struct.pack(f"<{len(tail)}H", *tail))
    assert len(record) == best[1]
    return record, True


def len_size(width, kept, bitmap):
    return HEADER.size + (LANES // 8 if bitmap else 0) + (kept * (8 + width) + 7) // 8 + 2 * (LANES - kept)


def access(record, compact):
    """Yield each restored lane and the byte intervals needed for that lane."""
    if not compact:
        for index in range(LANES):
            start = 2 + index * 2
            yield struct.unpack_from("<H", record, start)[0], ((0, 2), (start, start + 2))
        return
    _, bits, base, bitmap = HEADER.unpack_from(record)
    start = HEADER.size + (LANES // 8 if bitmap else 0)
    mask = int.from_bytes(record[HEADER.size:start], "little")
    width = 8 + bits
    tail = start + ((LANES - mask.bit_count()) * width + 7) // 8
    escape_index = offset = 0
    for index in range(LANES):
        if (mask >> index) & 1:
            left = tail + 2 * escape_index
            right = left + 2
            word = struct.unpack_from("<H", record, left)[0]
            escape_index += 1
        else:
            left = start + offset // 8
            right = start + (offset + width + 7) // 8
            value = (int.from_bytes(record[left:right], "little") >> (offset % 8)) & ((1 << width) - 1)
            word = ((value & 128) << 8) | ((base + (value >> 8)) << 7) | (value & 127)
            offset += width
        yield word, ((0, start), (left, right))


def quantize(word, scale, levels):
    return nearest(levels, abs(raw_integer(word)) << max(-scale, 0)) | ((word >> 8) & 128)


def operands(words):
    canonical = e4m3_prefix(words)
    _, scale = struct.unpack_from("<Bh", canonical)
    levels = tuple(value << max(scale, 0) for value in E4M3FN.codes)
    control, compact = streaming_record(words, scale)
    prefix = encode_prefix(words)
    fixed = (struct.pack("<h256H", scale, *words), False)
    assert decode(prefix) == words
    readers = {}
    for key, (record, packed) in (("fixed_bf16", fixed), ("packed_bf16", (control, compact))):
        assert struct.unpack_from("<h", record)[0] == scale
        restored, spans = zip(*access(record, packed), strict=True)
        assert restored == words
        assert bytes(quantize(word, scale, levels) for word in restored) == canonical[3:]
        readers[key] = (len(record), spans, True)
    if prefix[0] == PREFIX and align(len(prefix), ALIGNMENT) < align(len(fixed[0]), ALIGNMENT):
        assert prefix[:PREFIX_BYTES] == canonical
        # No per-lane vector operation on the narrow read route.
        readers["e4m3_prefix"] = (len(prefix), tuple(((0, 3), (3 + i, 4 + i)) for i in range(LANES)), False)
    else:
        readers["e4m3_prefix"] = readers["fixed_bf16"]
    return readers


def beat_frontier(spans, bandwidth, address_order):
    """Useful line arrivals with 32-byte transactions and known addresses."""
    seen = set()
    frontier = []
    lines_per_tick = bandwidth // ALIGNMENT
    for lane in spans:
        next_lines = {i for left, right in lane
                      for i in range(left // ALIGNMENT, (right - 1) // ALIGNMENT + 1)}
        seen.update(next_lines)
        issued = 1 + max(seen) if address_order else len(seen)
        frontier.append((issued + lines_per_tick - 1) // lines_per_tick)
    return frontier, (1 + max(seen) if address_order else len(seen)) * ALIGNMENT


def schedule(readers, lanes, gap):
    issues = []
    port_end = vector_end = 0
    reads = 0
    for packet, (arrivals, byte_count, quantized) in enumerate(readers):
        reuse = issues[packet - SLOTS] + 1 if packet >= SLOTS else 0
        start = max(port_end, reuse)
        port_end = start + arrivals[-1]
        reads += byte_count
        ready = port_end
        if quantized:
            # One tick from lane inputs to codes. Resource shared between packets.
            served = []
            for index, arrival in enumerate(arrivals):
                later = served[index - lanes] + 1 if index >= lanes else vector_end + 1
                served.append(max(start + arrival + 1, later))
            vector_end = served[-1]
            ready = vector_end
        earliest_issue = issues[-1] + gap if issues else 0
        issues.append(max(ready, earliest_issue))
    return dict(first=issues[0], last=issues[-1], read_bytes=reads)


def experiment(packets):
    readers = [operands(packet) for packet in packets]
    summary = {}
    for key in readers[0]:
        rows = [packet[key] for packet in readers]
        profiles = {}
        for bandwidth, order in product((32, 64, 128, 256), ("address", "demand")):
            streams = [(*beat_frontier(spans, bandwidth, order == "address"), quantized)
                       for _, spans, quantized in rows]
            for lanes, gap in product((32, 64, 128, 256), (1, 4, 8, 16)):
                profiles[f"{bandwidth}:{lanes}:{gap}:{order}"] = schedule(streams, lanes, gap)
        summary[key] = dict(retained=sum(align(row[0], ALIGNMENT) for row in rows),
                            needs_quantizer=sum(row[2] for row in rows), profiles=profiles)
    return summary


def controls():
    canonical = tuple(((0, 3), (i + 3, i + 4)) for i in range(LANES))
    prefix = (*beat_frontier(canonical, 32, True), False)
    assert schedule([prefix] * 4, 256, 1) == dict(first=9, last=36, read_bytes=1152)
    assert schedule([prefix] * 4, 256, 16)["last"] == 57
    for words in ((0, 0x8000) * (LANES // 2), (0x3f80,) * (LANES - 1) + (0xff7f,),
                  tuple((index % 255) << 7 for index in range(LANES))):
        operands(words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls()
    wan = [dict(call=call, pair=pair, position=position, result=experiment(frames[1] + frames[2]))
           for (call, pair, position), frames in cases()]
    ltx = [dict(operation=operation, step=step, result=experiment(packets))
           for operation, step, packets in ltx_rows()]
    assert len(wan) == 12 and len(ltx) == 6
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = json.dumps(dict(wan=wan, ltx=ltx), separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(out, mtime=0))


if __name__ == "__main__":
    main()
