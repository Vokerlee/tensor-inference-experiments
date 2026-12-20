"""Measure exact BF16 retention with the late gradient's physical read order."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
from zipfile import ZipFile
import zlib

from retained_bf16_packet import (
    EXPONENT, LANES, RAW, RAW_BYTES, WORDS, decode, encode_exponent, encode_prefix, pack,
)
from whole_receiver_data import npy


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "statistics"
PROTOCOL = ROOT / "data/learned-column-observer-20261216/protocol.json"
PARENT = REPORTS / "2026-12-20-gradient-receiver-certificate/result.json"
INDEPENDENT = REPORTS / "2026-12-04-spatial-grn-transport/spatial-grn-native224-20261204"
ARENA = 58_584
ROWS = 48
RAW_GROUP = 4
ALIGNMENT = PORT = 32
BACKING = 16
PANEL = 128
LANE_RATE = 128
DESCRIPTOR = 8


def align(n, step=ALIGNMENT):
    return ticks(n, step) * step


def ticks(amount, rate):
    return -(-amount // rate)


def authenticated(path, digest):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == digest
    return data


def bf16(word):
    # Nearest-even rounding of the archived finite FP32 words, as for the
    # parent numerical gradient experiment. Preserve the sign of zero.
    assert word & 0x7f800000 != 0x7f800000
    return ((word + 0x7fff + ((word >> 16) & 1)) >> 16) & 0xffff


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def exact_source(offsets):
    spec = json.loads(PROTOCOL.read_bytes())
    report = json.loads(gzip.decompress(authenticated(
        ROOT / spec["native_report"], spec["native_report_sha256"])))
    assert report["native_repeat_matches_bytes"]
    native, = report["calls"]
    blob = authenticated(ROOT / spec["native_archive"], spec["native_archive_sha256"])
    assert native["arrays_sha256"] == spec["native_archive_sha256"]
    with ZipFile(io.BytesIO(blob)) as archive:
        header, payload = npy(archive.read("source.npy"))
    assert header["descr"] == "<f4" and header["shape"] == (9216, 768)
    cohorts = []
    for offset in offsets:
        locations = [(offset + i * (header["shape"][0] - 1) // (ROWS - 1)) % header["shape"][0]
                     for i in range(ROWS)]
        cohorts.append([tuple(bf16(w) for w in struct.unpack_from("<768I", payload, row * 768 * 4))
                        for row in locations])
    return cohorts, dict(capture=native["layer"], sha256=spec["native_archive_sha256"])


def independent_source():
    name = "stages.1.blocks.1.mlp.grn"
    report = json.loads(gzip.decompress((INDEPENDENT / "report.json.gz").read_bytes()))
    call, = (r for r in report["calls"] if r["layer"] == name)
    archive_bytes = authenticated(INDEPENDENT / (name + ".npz"), call["arrays_sha256"])
    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        source_header, source = npy(archive.read("source.npy"))
        _, gamma = npy(archive.read("gamma.npy"))
        _, beta = npy(archive.read("beta.npy"))
        _, norm = npy(archive.read("original_n.npy"))
    batch, height, width, features = source_header["shape"]
    assert batch == 1 and features == 768 and source_header["descr"] == "<f4"
    params = [struct.unpack("<768f", values) for values in (gamma, beta, norm)]
    rows = []
    for i in range(ROWS):
        position = i * (height * width - 1) // (ROWS - 1)
        row = struct.unpack_from("<768f", source, position * 768 * 4)
        # An independently captured block with a declared finite GRN
        # reconstruction. No claim of bitwise matching a native FC2 trace.
        rows.append(tuple(bf16(f32_word(f32(v + f32(b + f32(g * f32(v * n))))))
                          for v, g, b, n in zip(row, *params, strict=True)))
    return rows, dict(capture=name, sha256=call["arrays_sha256"], kind="derived GRN output cast to BF16")


def narrow_exponents(words):
    exponents = [(word >> 7) & 255 for word in words]
    base = min(exponents)
    width = (max(exponents) - base).bit_length()
    if width > 7:
        return bytes([RAW]) + WORDS.pack(*words)
    fractions = bytes((word & 127) | ((word >> 8) & 128) for word in words)
    return bytes([EXPONENT, width, base]) + fractions + pack([e - base for e in exponents], width)


def field_oracle(words):
    first = bytes((word & 127) | ((word >> 8) & 128) for word in words)
    second = bytes((word >> 7) & 255 for word in words)
    record = zlib.compress(first + second, level=9)
    unpacked = zlib.decompress(record)
    assert tuple(((s & 128) << 8) | (e << 7) | (s & 127)
                 for s, e in zip(unpacked[:LANES], unpacked[LANES:], strict=True)) == tuple(words)
    return len(record)


@dataclass(frozen=True)
class Packet:
    start: int
    panels: tuple
    positions: tuple
    words: tuple


def packets(source, group, span):
    features = len(source[0])
    rows_per_packet = LANES // span
    assert group % rows_per_packet == features % span == 0
    results = []
    for begin in range(0, ROWS, group):
        for row in range(begin, begin + group, rows_per_packet):
            for feature in range(0, features, span):
                positions = tuple((i, k) for i in range(row, row + rows_per_packet)
                                  for k in range(feature, feature + span))
                words = tuple(source[i][k] for i, k in positions)
                panels = tuple(sorted({k // PANEL for _, k in positions}))
                results.append(Packet(begin, panels, positions, words))
    assert len({p for item in results for p in item.positions}) == len(results) * LANES
    assert len(results) * LANES == ROWS * features
    return results


def enumerate_records(source, group, span):
    payload = packets(source, group, span)
    records = {label: [] for label in ("raw", "minmax", "exponent", "prefix", "field_oracle")}
    for item in payload:
        records["raw"].append(RAW_BYTES)
        for label, fn in (("minmax", narrow_exponents), ("exponent", encode_exponent), ("prefix", encode_prefix)):
            encoded = fn(item.words)
            assert decode(encoded) == item.words
            records[label].append(min(len(encoded), RAW_BYTES))
        records["field_oracle"].append(min(field_oracle(item.words), RAW_BYTES))
    # Independently reconstruct the matrix engine's dense BF16 argument
    # tiles in its late panel order. A stored packet never changes token K.
    by_panel = [{(i, k): w for item in payload if band in item.panels
                 for (i, k), w in zip(item.positions, item.words, strict=True) if k // PANEL == band}
                for band in range(len(source[0]) // PANEL)]
    for band, words in enumerate(by_panel):
        assert tuple(words[i, k] for k in range(band * PANEL, (band + 1) * PANEL) for i in range(ROWS)) == tuple(
            source[i][k] for k in range(band * PANEL, (band + 1) * PANEL) for i in range(ROWS))
    return payload, records


def service(payload, lengths, group, span, name):
    """Fixed allocation, with full packet decode for every touched late panel."""
    features = len(payload) * LANES // ROWS
    aligned = [align(n) for n in lengths]
    aligned = [min(n, RAW_BYTES) for n in aligned]
    packed = sum(n < RAW_BYTES for n in aligned)
    transformed = span != LANES
    descriptor = align(len(payload) * DESCRIPTOR) if packed else 0
    occupied = descriptor
    write_peak = descriptor
    local_prep = 0
    prep_passes = 0
    landing = group * features * 2
    for start in range(0, ROWS, group):
        occupied += landing
        write_peak = max(write_peak, occupied)
        local_prep += landing
        for item, size in zip(payload, aligned, strict=True):
            if item.start != start:
                continue
            if size < RAW_BYTES:
                # The row-aligned input reaches the encoder directly. A
                # multirow packet pays a separate gather scratch and passes.
                scratch = RAW_BYTES if transformed else 0
                write_peak = max(write_peak, occupied + size + scratch)
                local_prep += RAW_BYTES + size + 2 * scratch
                prep_passes += 1 + int(transformed)
                occupied -= RAW_BYTES - size
            elif transformed:
                # A raw fallback remains at its original logical addresses.
                # Its segments stay live, so no release is credited here.
                continue
    settled = occupied
    read_peak = occupied
    late_read = 0
    decode_passes = 0
    for panel in range(features // PANEL):
        for item, size in zip(payload, aligned, strict=True):
            if panel not in item.panels:
                continue
            if size < RAW_BYTES:
                late_read += size
                decode_passes += 1
                read_peak = max(read_peak, occupied + RAW_BYTES)
            else:
                late_read += sum(2 for _, k in item.positions if k // PANEL == panel)
            if panel == item.panels[-1]:
                occupied -= size
    assert occupied == descriptor
    local = local_prep + late_read + 2 * descriptor
    modeled = ticks(local, PORT) + (prep_passes + decode_passes) * ticks(LANES, LANE_RATE)
    return dict(codec=name, group=group, feature_span=span, payload=sum(lengths),
                aligned=sum(aligned), descriptor=descriptor, settled=settled,
                write_peak=write_peak, read_peak=read_peak, peak=max(write_peak, read_peak),
                packed=packed, late_reads=late_read, decoded_packets=decode_passes,
                local_bytes=local, activation_ticks=modelled_or_none(name, modeled),
                shared_scratch_ticks=modelled_or_none(
                    name, modeled + 2 * decode_passes * ticks(RAW_BYTES, PORT)))


def modelled_or_none(name, ticks_total):
    # Standard DEFLATE is here only as an independently decodable byte
    # control. Its encode/decode service is not estimated by the lane pass.
    return None if name == "field_oracle" else ticks_total


def make_slab(items, line_bytes=ALIGNMENT, *, raw_packets=()):
    body = bytearray()
    compact = 0
    lengths = []
    for item in items:
        record = encode_exponent(item.words)
        if len(record) >= RAW_BYTES or (item.panels[0], item.start) in raw_packets:
            record = WORDS.pack(*item.words)
        else:
            compact += 1
        body.extend(struct.pack("<H", len(record)))
        body.extend(record)
        lengths.append(len(record))
    body.extend(bytes(align(len(body), line_bytes) - len(body)))
    offset = 0
    for item in items:
        size, = struct.unpack_from("<H", body, offset)
        offset += 2
        record = bytes(body[offset:offset + size])
        offset += size
        reconstructed = WORDS.unpack(record) if size == RAW_BYTES else decode(record)
        assert reconstructed == item.words
    assert offset + (-offset % line_bytes) == len(body)
    return len(body), lengths, compact


def slab_service(source, group, span):
    """Align the consumer's whole slab, retaining sequential size-tagged records."""
    payload = packets(source, group, span)
    features = len(source[0])
    bands = features // PANEL
    assert all(len(entry.panels) == 1 for entry in payload)
    # A pointer per (ingress group, consumer panel). A slab is read in its
    # entirety so no per-packet offset is retained.
    directory = align((ROWS // group) * bands * 4)
    occupied = directory
    write_peak = directory
    write_peak_fused = directory
    local_prep = 0
    prep_passes = 0
    decoded = 0
    stored = 0
    for start in range(0, ROWS, group):
        occupied += group * features * 2
        write_peak = max(write_peak, occupied)
        write_peak_fused = max(write_peak_fused, occupied)
        local_prep += group * features * 2
        for panel in range(bands):
            items = [p for p in payload if p.start == start and p.panels == (panel,)]
            size, lengths, compact = make_slab(items)
            stored += size
            decoded += compact
            local_prep += size + len(items) * RAW_BYTES * 3
            prep_passes += len(items) + compact
            for n in lengths:
                # The aligned tail is allocated before freeing a source
                # fragment. Pay one 32-byte coalescing buffer and one
                # 512-byte scratch if gather and encode are separate.
                write_peak = max(write_peak, occupied + 2 + n + ALIGNMENT + RAW_BYTES)
                write_peak_fused = max(write_peak_fused, occupied + 2 + n + ALIGNMENT)
                occupied += 2 + n - RAW_BYTES
            occupied += size - sum(n + 2 for n in lengths)
    assert occupied == directory + stored
    # The first slab needs a stripe decode slot. Subsequent reads free
    # each whole slab after its panel's last read.
    read_peak = occupied + (RAW_BYTES if decoded else 0)
    local = local_prep + stored + 2 * directory
    staged = ticks(local, PORT) + (prep_passes + decoded) * ticks(LANES, LANE_RATE)
    fused = staged - len(payload) * (2 * ticks(RAW_BYTES, PORT) + ticks(LANES, LANE_RATE))
    return dict(group=group, feature_span=span, directory=directory, settled=occupied,
                peak=max(write_peak, read_peak, occupied), peak_fused=max(write_peak_fused, read_peak, occupied),
                write_peak=write_peak, read_peak=read_peak, staged_ticks=staged, fused_ticks=fused,
                decoded_packets=decoded)


def backing_control(features, cap):
    group_bytes = RAW_GROUP * features * 2
    groups = ROWS // RAW_GROUP
    # Store spilled groups directly in backing after the exact FC2 read.
    # Fill the late argument tile from backing, with no second full local copy.
    retained = min(groups, cap // group_bytes)
    spilled = (groups - retained) * group_bytes
    total = ROWS * features * 2
    return dict(reserved_peak=retained * group_bytes, spilled_bytes=spilled,
                activation_ticks=ticks(total + total - spilled, PORT) + 2 * ticks(spilled, BACKING))


def analyze(source):
    cases = []
    for group, span in ((4, 256), (4, 64), (8, 32)):
        payload, encoded = enumerate_records(source, group, span)
        cases.extend(service(payload, sizes, group, span, label) for label, sizes in encoded.items())
    features = len(source[0])
    slabs = [slab_service(source, group, span) for group, span in ((4, 64), (8, 32), (2, 128))]
    return dict(cases=cases, slabs=slabs, backing=backing_control(features, ARENA), raw=ROWS * features * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parent_data = PARENT.read_bytes()
    offsets = json.loads(parent_data)["cohorts"]
    cohorts, primary = exact_source(offsets)
    other, independent = independent_source()
    results = [dict(offset=offset, **analyze(source)) for offset, source in zip(offsets, cohorts, strict=True)]
    reference = analyze(other)
    output = dict(status="complete", arena=ARENA, parent_sha256=sha256(parent_data).hexdigest(),
                  primary=primary, results=results, independent=independent, transfer=reference)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for item in [*results, dict(offset="transfer", **reference)]:
        print(item["offset"], [(r["codec"], r["feature_span"], r["settled"], r["peak"], r["activation_ticks"])
                               for r in item["cases"]])


if __name__ == "__main__":
    main()
