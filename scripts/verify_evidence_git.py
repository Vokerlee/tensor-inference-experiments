#!/usr/bin/env python3
"""Verify archived evidence against immutable Git objects, including ignored logs.

Reads index/evidence manifests from the selected commit. A file on disk cannot
satisfy a missing Git blob. This checks preservation, not scientific validity.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess


class GitBlobs:
    def __init__(self, repository):
        self.process = subprocess.Popen(
            ["git", "cat-file", "--batch"],
            cwd=repository,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def read(self, identity):
        self.process.stdin.write(identity.encode() + b"\n")
        self.process.stdin.flush()
        header = self.process.stdout.readline().decode().strip().split()
        if len(header) != 3 or header[0] != identity or header[1] != "blob":
            raise ValueError(f"Git blob unavailable: {identity}")
        size = int(header[2])
        data = self.process.stdout.read(size)
        if len(data) != size or self.process.stdout.read(1) != b"\n":
            raise ValueError("incomplete Git blob stream")
        return data

    def close(self):
        self.process.stdin.close()
        self.process.stdout.close()
        status = self.process.wait(timeout=10)
        error = self.process.stderr.read().decode(errors="replace")
        self.process.stderr.close()
        if status:
            raise ValueError(f"Git blob reader failed: {error.strip()}")


def verify(repository, *, revision="HEAD", prefix="reports/statistics", contents=True):
    repository = Path(repository)
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"],
        cwd=repository,
        text=True,
    ).strip()
    raw = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", commit, "--", prefix], cwd=repository
    )
    tree = {}
    for record in raw.split(b"\0"):
        if record:
            metadata, path = record.split(b"\t", 1)
            _, kind, identity = metadata.split()
            if kind == b"blob":
                tree[path.decode()] = identity.decode()
    expected = {}
    references = 0
    manifests = 0
    reader = GitBlobs(repository)
    try:
        for path, identity in tree.items():
            if PurePosixPath(path).name not in ("index.json", "evidence.json"):
                continue
            document = json.loads(reader.read(identity))
            for entry in document.get("files", []):
                if not isinstance(entry, dict) or not isinstance(
                    entry.get("archive"), str
                ):
                    continue
                relative = PurePosixPath(entry["archive"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(
                        f"manifest attachment path escapes its directory: {path}"
                    )
                target = str(PurePosixPath(path).parent / relative)
                if target not in tree:
                    raise ValueError(
                        f"manifest attachment missing from Git commit: {target}"
                    )
                sha = entry.get("archive_sha256", entry.get("sha256"))
                size = entry.get("archive_bytes", entry.get("bytes"))
                if not isinstance(sha, str) or not isinstance(size, int):
                    raise ValueError(f"attachment identity missing in manifest: {path}")
                record = {
                    "sha256": sha,
                    "bytes": size,
                    "payload_sha256": entry.get("payload_sha256"),
                    "payload_bytes": entry.get("payload_bytes"),
                }
                if target in expected and expected[target] != record:
                    raise ValueError(f"conflicting aliases for attachment: {target}")
                expected[target] = record
                references += 1
            manifests += 1
        checked = 0
        payloads = 0
        if contents:
            for path, entry in expected.items():
                data = reader.read(tree[path])
                if (
                    len(data) != entry["bytes"]
                    or hashlib.sha256(data).hexdigest() != entry["sha256"]
                ):
                    raise ValueError(f"Git blob differs from manifest: {path}")
                checked += 1
                if entry["payload_sha256"] is not None:
                    payload = gzip.decompress(data)
                    if (
                        len(payload) != entry["payload_bytes"]
                        or hashlib.sha256(payload).hexdigest()
                        != entry["payload_sha256"]
                    ):
                        raise ValueError(
                            f"compressed statistical payload differs from manifest: {path}"
                        )
                    payloads += 1
    finally:
        reader.close()
    return {
        "status": "complete",
        "revision": commit,
        "manifests": manifests,
        "attachment_references": references,
        "unique_attachments": len(expected),
        "git_blob_hashes_checked": checked,
        "gzip_payloads_checked": payloads,
        "scope": "Archive preservation only; numerical/scientific validity needs independent evaluation",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--prefix", default="reports/statistics")
    parser.add_argument("--presence-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            verify(
                args.repository,
                revision=args.revision,
                prefix=args.prefix,
                contents=not args.presence_only,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
