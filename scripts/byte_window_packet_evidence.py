"""Reusable exact packet checks and transaction/byte evidence helpers."""

import hashlib

from byte_window_packet import decode, reframe

BEATS = (64, 128, 256)


def same_words(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def verify_packet(packet, codes, z, steps, offset, *, alignment=1):
    decoded = decode(packet.payload, row_alignment=alignment)
    for actual, expected in (
        (decoded.codes, codes),
        (decoded.zero_point, z),
        (decoded.steps, steps),
    ):
        same_words(actual, expected)
    if offset is not None:
        same_words(decoded.offset, offset)
    else:
        assert decoded.offset is None


def packet_record(packet, codes, z, steps, offset, *, full_alignment_check):
    verify_packet(packet, codes, z, steps, offset)
    result = dict(
        encoded_bytes=len(packet.payload),
        packet_sha256=hashlib.sha256(packet.payload).hexdigest(),
        compact_row_bytes=list(packet.row_bytes),
        statistics=packet.statistics,
        row_aligned_bytes={},
        stream_beats={},
        row_aligned_beats={},
    )
    for beat in BEATS:
        framed = reframe(packet, beat)
        if full_alignment_check:
            verify_packet(framed, codes, z, steps, offset, alignment=beat)
        result["row_aligned_bytes"][str(beat)] = len(framed.payload)
        result["stream_beats"][str(beat)] = (len(packet.payload) + beat - 1) // beat
        result["row_aligned_beats"][str(beat)] = len(framed.payload) // beat
    return result


def accumulate(total, record, *, panels):
    for key in ("encoded_bytes",):
        total[key] = total.get(key, 0) + record[key]
    for name in (
        "row_aligned_bytes",
        "stream_beats",
        "row_aligned_beats",
        "statistics",
    ):
        target = total.setdefault(name, {})
        for key, value in record[name].items():
            target[key] = target.get(key, 0) + value
    for layout in ("stream", "row_aligned"):
        target = total.setdefault(layout + "_arg_read_beats", {})
        for key, value in record[layout + "_beats"].items():
            target[key] = target.get(key, 0) + value * panels
