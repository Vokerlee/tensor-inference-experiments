"""Measure exact refinement of prepared operands from two learned convolution lowerings."""

from itertools import product
from math import fsum
import struct
from zipfile import ZipFile

from bf16_operand_extension import (
    bf16_code, cells_index, decode_packet, encode_packet, extension_index, ideal_cells, recover_word,
)
from causal_operand_refinement import CodecProfile, simulate
from inverse_state_schedule import RASTER
from learned_column_observer_inputs import bf16
from ltx_banked_lowering_schedule import MODES, PATCH, load, packet_groups
from ltx_common_mode_gate import NATIVE, NATIVE_CAPTURE, checked_file, read_files
from ltx_inverse_capacity_replay import anchors, feeder
from ltx_lowering_receiver_comparison import load_array
from ltx_operand_link import deadlines
from operand_link_reservation import Operand
from paired_convolution_lowering import INPUT


def bf16_word(value):
    as_float = struct.unpack("<I", struct.pack("<f", bf16(value)))[0]
    return as_float >> 16


def patch_at(patches, region, channels, channel, t, y, x):
    return patches[(((region * channels + channel) * 4 + t) * 6 + y) * 6 + x]


def sample_operand(mode, packets, patch, region, channels, valid, tile, weight, index):
    values = []
    zeros = []
    if mode == MODES[0]:
        for row, col, chunk in packets[index]:
            t, y = divmod(row, 6)
            for lane in range(16):
                value = bf16_word(patch_at(patch, region, channels, 16 * chunk + lane, t, y, col))
                zero = not valid[row * 6 + col]
                assert not zero or value == 0
                values.append(value)
                zeros.append(zero)
    else:
        tiles = tuple(product(range(2), (0, 2), (0, 2)))
        t0, y0, x0 = tiles[tile]
        plane, fragment = weight
        py, px = divmod(plane, 4)
        support = [(j, i, sy * sx)
                   for j, sy in enumerate(INPUT[py]) for i, sx in enumerate(INPUT[px]) if sy and sx]
        assert support
        words = tuple(product(range(3), range(channels // 16)))[16 * fragment:16 * (fragment + 1)]
        for t, chunk in words:
            zero = all(not valid[((t0 + t) * 6 + y0 + j) * 6 + x0 + i] for j, i, _ in support)
            for lane in range(16):
                terms = [sign * patch_at(patch, region, channels, 16 * chunk + lane, t0 + t, y0 + j, x0 + i)
                         for j, i, sign in support]
                value = bf16_word(fsum(terms))
                assert not zero or value == 0
                values.append(value)
                zeros.append(zero)
    assert 0 < len(values) <= 256
    count = 256 - len(values)
    return tuple(values + [0] * count), tuple(zeros + [True] * count)


def covering_scale(words):
    peak = max(word & 0x7fff for word in words)
    if not peak:
        return 0
    power = max(1, peak >> 7) - 134
    while bf16_code(peak, power) > 127:
        power += 1
    return power


def omit_known_padding(words, codes, mask, scale, table):
    """The mask is available from the address plan before the data."""
    payload = index = 0
    for word, code, zero in zip(words, codes, mask, strict=True):
        if zero:
            assert word == 0 and code == 0
        else:
            rank, width = extension_index(word, scale, code, table)
            payload |= rank << index
            index += width
    encoded = payload.to_bytes(-(-index // 8), "little")
    value = int.from_bytes(encoded, "little")
    restored = []
    used = 0
    for code, zero in zip(codes, mask, strict=True):
        if zero:
            restored.append(0)
        else:
            width = 16 if not code else table[abs(code)][1]
            restored.append(recover_word(code, value & ((1 << width) - 1), scale, table))
            value >>= width
            used += width
    assert tuple(restored) == tuple(words) and not value
    assert len(encoded) == -(-used // 8)
    return len(encoded)


def extensions(words, mask, table):
    scale = covering_scale(words)
    whole, padding = [], []
    for first in (0, 128):
        part = words[first:first + 128]
        prefix, suffix = encode_packet(part, scale, table)
        assert decode_packet(prefix, suffix, table) == tuple(part)
        codes = [value for (value,) in struct.iter_unpack("<b", prefix[4:])]
        whole.append(len(suffix))
        padding.append(omit_known_padding(part, codes, mask[first:first + 128], scale, table))
    return dict(plain=whole, geometry=padding, known_zeros=sum(mask), scale=scale)


def prepared():
    ledger, _, digest = load()
    table = cells_index(ideal_cells())
    native = read_files(NATIVE)
    archive_by_operator = {}
    records = []
    for operator, region, channels, _, mask in anchors(ledger):
        if operator not in archive_by_operator:
            relative = f"{NATIVE_CAPTURE}/call{operator:03d}.npz"
            with ZipFile(checked_file(NATIVE, relative, native)) as archive:
                shape, patches = load_array(archive, "patches", "<f4")
                assert shape[1:] == (channels, *PATCH)
            archive_by_operator[operator] = patches
        patch = archive_by_operator[operator]
        for mode in MODES:
            plan = feeder(mode, channels, mask, (0,) if mode == MODES[0] else RASTER, False)
            assert plan is not None
            first = sorted(plan["ready"].items(), key=lambda row: (row[1], row[0]))[:8]
            packets = [packet for items in packet_groups(mode, channels // 16) for _, packet in items]
            release = [at - first[0][1] for _, at in first]
            samples = [extensions(*sample_operand(mode, packets, patch, region, channels, mask, tile, weight, index), table)
                       for (tile, weight, index), _ in first]
            assert len(samples) == 8
            records.append(dict(operator=operator, region=region, mode=mode, channels=channels,
                                releases=release, operands=samples))
    assert len(records) == 30
    return digest, records


def service(records):
    scenarios = []
    for record, (bandwidth, aligned, sideband), decode, arrival in product(
            records, ((128, False, False), (256, True, True)), (0, 1, 2, 4), ("bank", "resident")):
        release = record["releases"] if arrival == "bank" else [0] * 8
        wide, clock = deadlines(release, bandwidth, aligned, 1)
        operands = tuple(Operand(at, at, left, right, left, False)
                         for at, (left, right) in zip(release, wide, strict=True))
        profile = CodecProfile(bandwidth, 2, 1, decode, aligned, sideband)
        comparison = {}
        for variant in ("plain", "geometry"):
            suffixes = {i: row[variant] for i, row in enumerate(record["operands"])}
            output = simulate(operands, suffixes, profile, "lossless")
            end = 0
            for pair in output.pop("arrivals"):
                for time in pair:
                    end = max(end, time) + 1
            assert end <= clock and not output["narrow"]
            comparison[variant] = output | dict(matrix=end)
        scenarios.append(dict(operator=record["operator"], region=record["region"], mode=record["mode"],
                              source=arrival, bandwidth=bandwidth, aligned=aligned, decode=decode,
                              wide=clock, wide_bytes=4096, results=comparison))
    return scenarios


def study():
    digest, records = prepared()
    scenarios = service(records)
    assert len(scenarios) == 480
    return dict(ledger=digest, records=records, scenarios=scenarios)
