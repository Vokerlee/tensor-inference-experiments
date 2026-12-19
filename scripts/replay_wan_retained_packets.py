"""Audit exact Wan history packets and account for both late read modes."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from conv_lattice_promotion import raw_integer
from dyadic_activation_codebook import E4M3FN
from learned_wan_receiver_admission import PROTOCOL, ROOT, wan_source_words
from retained_bf16_packet import (
    LANES, PREFIX, PREFIX_BYTES, RAW, RAW_BYTES, decode, e4m3_prefix,
    encode_exponent, encode_prefix, raw_record,
)


def cases():
    spec = json.loads(PROTOCOL.read_bytes())
    capture_path = spec["capture"] + "/report.json.gz"
    capture_blob = (ROOT / capture_path).read_bytes()
    assert sha256(capture_blob).hexdigest() == spec["files"][capture_path]
    capture = json.loads(gzip.decompress(capture_blob))
    for index, (_, call) in enumerate(spec["pairs"]):
        sample = capture["calls"][call]
        path = spec["capture"] + "/" + sample["arrays"]
        archive = (ROOT / path).read_bytes()
        assert sha256(archive).hexdigest() == sample["arrays_sha256"] == spec["files"][path]
        position = spec["positions"][index % len(spec["positions"])]
        for pair, location, frames in wan_source_words(archive, (position,)):
            yield (call, pair, location), frames


def controls():
    patterns = {
        "signed_zero": (0, 0x8000) * (LANES // 2),
        "narrow_exponents": tuple(0x3f80 + index % 20 for index in range(LANES)),
        "exception": (0x3f80,) * (LANES - 1) + (0xff7f,),
        "exponent_spread": tuple((index % 255) << 7 for index in range(LANES)),
        "subnormal": tuple(index // 2 | ((index % 2) << 15) for index in range(LANES)),
        "mixed_sign": tuple((0x3f70 + index % 32) | ((index % 2) << 15) for index in range(LANES)),
    }
    output = {}
    for name, words in patterns.items():
        records = [encode_exponent(words), encode_prefix(words)]
        assert all(decode(record) == words for record in records)
        output[name] = [[record[0], len(record)] for record in records]
    return output


def align(size, quantum):
    return (size + quantum - 1) // quantum * quantum


def account(records, quantum, late, fixed=False):
    live = len(records) * RAW_BYTES
    peak = live
    writes = 0
    reads = 0
    decoded = 0
    quantized = 0
    for record in records:
        if fixed:
            continue
        size = align(len(record), quantum)
        # Keep the original in place when conversion has no aligned capacity benefit.
        if size >= RAW_BYTES:
            continue
        peak = max(peak, live + size)
        live += size - RAW_BYTES
        writes += size
    settled = live
    live += len(records) // 2 * RAW_BYTES
    peak = max(peak, live)
    first_read_peak = live
    for index, record in enumerate(records):
        size = align(len(record), quantum)
        compact = not fixed and size < RAW_BYTES
        ready = compact and record[0] == PREFIX and late == "narrow"
        if ready:
            read = align(PREFIX_BYTES, quantum)
            scratch = 0
        else:
            read = size if compact else RAW_BYTES
            scratch = RAW_BYTES if compact else 0
            decoded += LANES if compact else 0
            if late == "narrow":
                scratch += align(PREFIX_BYTES, quantum)
                quantized += LANES
        reads += read
        peak = max(peak, live + scratch)
        if index == 0:
            first_read_peak = live + scratch
        live -= size if compact else RAW_BYTES
    return dict(settled=settled, peak=peak, first_read_peak=first_read_peak, history_writes=writes,
                history_reads=reads, decoded_lanes=decoded, late_quantized_lanes=quantized)


def compare(case, frames):
    history = frames[1] + frames[2]
    choices = {"raw": [], "exponent": [], "prefix": []}
    for words in history:
        raw = raw_record(words)
        prefix = encode_prefix(words)
        exponent = encode_exponent(words)
        assert decode(prefix) == decode(exponent) == decode(raw) == words
        canonical = e4m3_prefix(words)
        assert canonical == e4m3_prefix(decode(exponent))
        if prefix[0] == PREFIX:
            assert prefix[:PREFIX_BYTES] == canonical
        # Independently check the narrow stream against the existing numeric path.
        source = tuple(map(raw_integer, words))
        scale = E4M3FN.cover(max(map(abs, source)))
        common = max(0, -scale)
        expected = E4M3FN.codes_on_lattice(source, scale, common)
        actual = tuple((-1 if code & 128 else 1) * (E4M3FN.codes[code & 127] << (scale + common))
                       for code in canonical[3:])
        assert actual == expected
        for key, record in zip(choices, (raw, exponent, prefix), strict=True):
            choices[key].append(record)
    return dict(call=case[0], pair=case[1], position=case[2], formats={
        key: dict(raw_record_bytes=sum(map(len, records)),
                  digest=sha256(b"".join(records)).hexdigest(),
                  tags=Counter(record[0] for record in records),
                  schedules={str(align_to): {late: account(records, align_to, late, key == "raw")
                                             for late in ("wide", "narrow")}
                             for align_to in (1, 16, 32, 64)})
        for key, records in choices.items()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    results = [compare(case, frames) for case, frames in cases()]
    assert len(results) == 12
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(controls=checked, records=results, lanes=LANES)
    args.output.write_bytes(json.dumps(report, indent=2, sort_keys=True).encode() + b"\n")
    for mode in ("wide", "narrow"):
        for key in ("raw", "exponent", "prefix"):
            rows = [entry["formats"][key]["schedules"]["32"][mode] for entry in results]
            bounds = {field: [min(row[field] for row in rows), max(row[field] for row in rows)] for field in rows[0]}
            print(key, mode, json.dumps(bounds, sort_keys=True))


if __name__ == "__main__":
    main()
