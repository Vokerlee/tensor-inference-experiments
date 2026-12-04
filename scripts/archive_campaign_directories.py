#!/usr/bin/env python3
"""Preserve explicitly selected campaign directories, including interrupted ones.

Reports use the existing deterministic JSON archive. NPZ, RGB and media
inputs, source snapshots and logs are byte-preserved; PNG previews can be
regenerated from the arrays. Checkpoints are deliberately outside this set.
"""

import argparse
import json
import os
from pathlib import Path
import shutil

from archive_selective_reference_evidence import digest, verify_all
from archive_statistics import archive


SUFFIXES = {".npz", ".rgb", ".mp4", ".avi", ".webm", ".json", ".py", ".log"}


def create(
    root: Path,
    campaigns: list[Path],
    destination: Path,
    supplements=(),
    *,
    hardlink_files=False
):
    root = root.resolve()
    directories = [path.resolve() for path in campaigns]
    if not directories or len(set(directories)) != len(directories):
        raise ValueError("nonempty unique campaign directories required")
    reports = [directory / "report.json" for directory in directories]
    if hardlink_files and any(
        json.loads(path.read_text())["status"] != "complete" for path in reports
    ):
        raise ValueError("hardlink only completed evidence; never mutate linked inputs")
    files = set()
    for directory in directories:
        directory.relative_to(root)
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in SUFFIXES and path not in reports:
                path.resolve().relative_to(root)
                files.add(path)
    for path in supplements:
        path = path.resolve()
        path.relative_to(root)
        if path in reports or path in files:
            raise ValueError("duplicate campaign supplement")
        files.add(path)
    prepared = [
        (path, path.relative_to(root), path.stat().st_size, digest(path))
        for path in sorted(files)
    ]
    archive(root, destination, reports)
    evidence = {
        "schema": 1,
        "content_deduplicated": True,
        "files": [],
        "limitations": [
            "Campaign states are retained; an interrupted run is not silently marked complete",
            "Only explicit directories and suffixes are archived; PNG previews are regenerable",
            "File integrity is separate from scientific validity and transitive source completeness",
        ],
    }
    stored = {}
    for path, relative, size, sha in prepared:
        target = stored.get(sha)
        if target is None:
            target = relative
            copied = destination / target
            copied.parent.mkdir(parents=True, exist_ok=True)
            if hardlink_files:
                # Opt-in, same-filesystem immutable inputs only. Fail rather than
                # silently allocating another large copy on a different device.
                os.link(path, copied)
            else:
                shutil.copyfile(path, copied)
            stored[sha] = target
        evidence["files"].append(
            {
                "source": str(relative),
                "archive": str(target),
                "bytes": size,
                "sha256": sha,
                "kind": "campaign-file",
            }
        )
    (destination / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return verify_all(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--campaign", type=Path, action="append", required=True)
    parser.add_argument("--supplement", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--hardlink-files",
        action="store_true",
        help="Link completed immutable attachments; future input writes also affect the capsule",
    )
    args = parser.parse_args()
    print(
        create(
            args.root,
            args.campaign,
            args.output,
            args.supplement,
            hardlink_files=args.hardlink_files,
        )
    )


if __name__ == "__main__":
    main()
