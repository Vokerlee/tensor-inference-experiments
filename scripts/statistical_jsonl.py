"""Stream statistical JSONL attachments without expanding whole gzip payloads."""

import gzip
import hashlib
from io import BytesIO
import json


def file_digest(path):
    state = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            state.update(chunk)
    return state.hexdigest()


def lines(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def prepare(path, portable_payload):
    """Preserve unchanged gzip bytes; normalize reviewed paths in two passes."""
    payload_hash, payload_bytes, normalized, count = hashlib.sha256(), 0, [], 0
    with lines(path) as stream:
        for count, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError("nonempty JSONL records required")
            _, fields = portable_payload(line)
            normalized.extend(f"/records/{count - 1}{field}" for field in fields)
            payload_hash.update(line)
            payload_bytes += len(line)
    if not count:
        raise ValueError("nonempty JSONL records required")
    output = BytesIO()
    if path.suffix == ".gz" and not normalized:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                output.write(chunk)
    else:
        if normalized:
            payload_hash, payload_bytes = hashlib.sha256(), 0
        with (
            gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed,
            lines(path) as stream,
        ):
            for line in stream:
                if normalized:
                    payload, _ = portable_payload(line)
                    line = (
                        json.dumps(
                            json.loads(payload), separators=(",", ":"), allow_nan=False
                        )
                        + "\n"
                    ).encode()
                    payload_hash.update(line)
                    payload_bytes += len(line)
                compressed.write(line)
    return output.getvalue(), dict(
        source_sha256=file_digest(path),
        source_bytes=path.stat().st_size,
        payload_sha256=payload_hash.hexdigest(),
        payload_bytes=payload_bytes,
        normalized_fields=normalized,
        source_format="jsonl",
    )


def verify(path, entry):
    state, size, count = hashlib.sha256(), 0, 0
    with gzip.open(path, "rb") as stream:
        for line in stream:
            if not line.strip():
                raise ValueError("nonempty JSONL records required")
            json.loads(line)
            state.update(line)
            size += len(line)
            count += 1
    if (
        not count
        or state.hexdigest() != entry["payload_sha256"]
        or size != entry["payload_bytes"]
        or path.stat().st_size != entry["archive_bytes"]
        or file_digest(path) != entry["archive_sha256"]
    ):
        raise ValueError(f"archive integrity mismatch: {path.name}")
