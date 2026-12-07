#!/usr/bin/env python3
"""Preserve complete JSON statistics with deterministic compression and hashes."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import statistical_jsonl


LOCAL_FIELDS = {
    ("settings", "library"),
    ("settings", "output"),
    ("snapshot",),
    ("profile",),
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def portable_payload(raw: bytes) -> tuple[bytes, list[str]]:
    """Normalize only declared machine-local paths; retain every numerical value."""
    document = json.loads(raw)
    changed = []

    def visit(value, location=()):
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = visit(item, (*location, key))
            return value
        if isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = visit(item, (*location, str(index)))
            return value
        if isinstance(value, str) and "/home/" in value:
            if location not in LOCAL_FIELDS or not value.startswith("/home/"):
                raise ValueError(
                    f"unreviewed machine-local path at {'/'.join(location)}"
                )
            changed.append("/" + "/".join(location))
            return "<local-path>/" + Path(value).name
        return value

    normalized = visit(document)
    if not changed:
        return raw, changed
    return (json.dumps(normalized, indent=2, allow_nan=False) + "\n").encode(), changed


def portable_statistics(raw: bytes, source_format: str) -> tuple[bytes, list[str]]:
    if source_format == "json":
        return portable_payload(raw)
    if source_format != "jsonl":
        raise ValueError("unsupported statistical source format")
    lines = raw.splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError("nonempty JSONL records required")
    records = []
    changed = []
    for index, line in enumerate(lines):
        payload, fields = portable_payload(line)
        records.append(json.loads(payload))
        changed.extend(f"/records/{index}{field}" for field in fields)
    if not changed:
        return raw, changed
    payload = "".join(
        json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
        for record in records
    )
    return payload.encode(), changed


def archive(root: Path, destination: Path, inputs: list[Path]) -> dict:
    root = root.resolve()
    paths = sorted((path.resolve() for path in inputs), key=str)
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate inputs")
    # Validate the complete batch before creating an immutable destination.
    prepared = []
    targets = set()
    for path in paths:
        relative = path.relative_to(root)
        source_format = (
            "jsonl" if path.name.endswith((".jsonl", ".jsonl.gz")) else "json"
        )
        target = relative if path.suffix == ".gz" else Path(str(relative) + ".gz")
        if target in targets:
            raise ValueError("inputs resolve to the same archive attachment")
        targets.add(target)
        if source_format == "jsonl":
            compressed, metadata = statistical_jsonl.prepare(path, portable_payload)
            prepared.append((relative, target, compressed, metadata))
            continue
        raw = path.read_bytes()
        already_compressed = path.suffix == ".gz"
        source_format = (
            "jsonl" if path.name.endswith((".jsonl", ".jsonl.gz")) else "json"
        )
        decoded = gzip.decompress(raw) if already_compressed else raw
        payload, normalized = portable_statistics(decoded, source_format)
        report = json.loads(payload) if source_format == "json" else {}
        identity = {
            key: report[key]
            for key in ("model", "experiments", "engine")
            if isinstance(report, dict) and key in report
        }
        # Preserve referenced attachment hashes when no normalization is needed.
        compressed = (
            raw
            if already_compressed and not normalized
            else gzip.compress(payload, compresslevel=9, mtime=0)
        )
        metadata = dict(
            source_sha256=digest(raw),
            payload_sha256=digest(payload),
            source_bytes=len(raw),
            payload_bytes=len(payload),
            normalized_fields=normalized,
            **identity,
            source_format=source_format,
        )
        prepared.append((relative, target, compressed, metadata))
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": 1,
        "files": [],
        "limitations": [
            "Archiving preserves recorded evidence; it does not verify scientific validity or source cleanliness",
            "Missing/dirty source metadata and preliminary runs remain as recorded",
            "Only listed machine-local path fields are normalized; scientific numerical values are unchanged",
            "Checkpoints, generated images and numerical output arrays are separate from these JSON statistics",
        ],
    }
    for relative, target, compressed, metadata in prepared:
        output = destination / target
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(compressed)
        manifest["files"].append(
            {
                "source": relative.as_posix(),
                "archive": target.as_posix(),
                "archive_sha256": digest(compressed),
                "archive_bytes": len(compressed),
                **metadata,
            }
        )
    (destination / "index.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return manifest


def verify(destination: Path) -> dict:
    manifest = json.loads((destination / "index.json").read_bytes())
    for entry in manifest["files"]:
        relative = Path(entry["archive"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("archive path escapes destination")
        if entry.get("source_format", "json") == "jsonl":
            statistical_jsonl.verify(destination / relative, entry)
            continue
        compressed = (destination / relative).read_bytes()
        payload = gzip.decompress(compressed)
        if (
            digest(compressed) != entry["archive_sha256"]
            or digest(payload) != entry["payload_sha256"]
            or len(compressed) != entry["archive_bytes"]
            or len(payload) != entry["payload_bytes"]
        ):
            raise ValueError(f"archive integrity mismatch: {relative}")
        if entry.get("source_format", "json") == "jsonl":
            for line in payload.splitlines():
                json.loads(line)
        else:
            json.loads(payload)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--input", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        if args.input:
            parser.error("verification does not accept inputs")
        manifest = verify(args.output)
    else:
        if not args.input:
            parser.error("archive creation requires explicit --input files")
        manifest = archive(args.root, args.output, args.input)
        verify(args.output)
    print(f"Verified {len(manifest['files'])} statistical JSON payloads")


if __name__ == "__main__":
    main()
