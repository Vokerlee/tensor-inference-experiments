"""Losslessly retain a hosted log without duplicating its result capsule.

This module handles bytes and hashes only; it never imports result arrays.
Timestamp/BOM prefixes and interleaved stderr stay literal. Base64 payload
segments reference the already retained capsule and reconstruct exactly.
"""

import argparse
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re


MAX_CAPSULE = 8 * 1024**2
MAX_LOG = 32 * 1024**2
TIMESTAMP = re.compile(rb"^(?:\xef\xbb\xbf)?\d{4}-\d\d-\d\dT[^ ]+ ")
PAYLOAD = re.compile(rb"[A-Za-z0-9+/=]+")


def restore(record, capsule):
    if record["version"] != 1 or len(capsule) > MAX_CAPSULE:
        raise ValueError("Unsupported log archive or oversized capsule")
    if sha256(capsule).hexdigest() != record["capsule_sha256"]:
        raise ValueError("Capsule identity changed")
    encoded = base64.b64encode(capsule)
    result = bytearray()
    for piece in record["pieces"]:
        if "literal" in piece:
            result.extend(base64.b64decode(piece["literal"], validate=True))
        else:
            start, length = piece["capsule_base64"]
            if start < 0 or length < 1 or start + length > len(encoded):
                raise ValueError("Invalid capsule slice")
            result.extend(encoded[start:start + length])
        if len(result) > MAX_LOG:
            raise ValueError("Reconstructed log exceeds the size limit")
    raw = bytes(result)
    if len(raw) != record["raw_log_bytes"] or sha256(raw).hexdigest() != record["raw_log_sha256"]:
        raise ValueError("Reconstructed log identity changed")
    return raw


def pack(raw_log, capsule):
    if len(raw_log) > MAX_LOG or len(capsule) > MAX_CAPSULE:
        raise ValueError("Log or capsule exceeds the metadata archive limit")
    encoded = base64.b64encode(capsule)
    pieces, literal = [], bytearray()
    cursor = starts = ends = 0
    active = False
    for line in raw_log.splitlines(keepends=True):
        match = TIMESTAMP.match(line)
        prefix_size = match.end() if match else 0
        body = line[prefix_size:].rstrip(b"\r\n")
        if body == b"BEGIN_RESEARCH_CAPSULE":
            starts += 1
            active = True
        elif body == b"END_RESEARCH_CAPSULE":
            ends += 1
            active = False
        elif active and PAYLOAD.fullmatch(body):
            if body != encoded[cursor:cursor + len(body)]:
                raise ValueError("The logged payload differs from the retained capsule")
            literal.extend(line[:prefix_size])
            pieces.append({"literal": base64.b64encode(literal).decode("ascii")})
            literal.clear()
            pieces.append({"capsule_base64": [cursor, len(body)]})
            literal.extend(line[prefix_size + len(body):])
            cursor += len(body)
            continue
        literal.extend(line)
    if starts != 1 or ends != 1 or cursor != len(encoded):
        raise ValueError("Exactly one complete capsule payload is required")
    pieces.append({"literal": base64.b64encode(literal).decode("ascii")})
    record = dict(version=1, capsule_sha256=sha256(capsule).hexdigest(),
                  raw_log_sha256=sha256(raw_log).hexdigest(), raw_log_bytes=len(raw_log), pieces=pieces)
    if restore(record, capsule) != raw_log:
        raise ValueError("Log reconstruction is not byte-exact")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pack", "restore"))
    parser.add_argument("input", type=Path)
    parser.add_argument("capsule", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    capsule = args.capsule.read_bytes()
    if args.operation == "pack":
        record = pack(args.input.read_bytes(), capsule)
        result = gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0)
    else:
        record = json.loads(gzip.decompress(args.input.read_bytes()))
        result = restore(record, capsule)
    with args.output.open("xb") as stream:
        stream.write(result)


if __name__ == "__main__":
    main()
