"""Shared local-only checkpoint, source-provenance and atomic-report helpers."""

import json
from pathlib import Path
import subprocess

from array_evidence_audit import digest


def save_report(path, report):
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(payload)
    temporary.replace(path)


def complete_report(directory):
    report = json.loads((directory / "report.json").read_text())
    if report["status"] != "complete":
        raise ValueError("a complete input report is required")
    return report


def source_provenance(root, names):
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root):
        raise ValueError("commit experiment sources before recording evidence")
    hashes = {}
    for name in names:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("source names must be direct script filenames")
        hashes[name] = digest(root / "scripts" / name)
    return {
        "experiments": {
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "dirty": False,
        },
        "source_sha256": hashes,
    }


def local_checkpoint(repository, revision, override=None):
    path = (
        override
        if override is not None
        else (
            Path.home()
            / ".cache/huggingface/hub"
            / ("models--" + repository.replace("/", "--"))
            / "snapshots"
            / revision
        )
    )
    if not path.is_dir():
        raise ValueError(
            "the pinned checkpoint must already exist locally; no download is performed"
        )
    return path


def checkpoint_hashes(directory, folders):
    hashes = {}
    for folder in folders:
        relative = Path(folder)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("checkpoint folder escapes its root")
        for path in sorted((directory / relative).iterdir()):
            if path.is_file():
                hashes[str(path.relative_to(directory))] = digest(path)
    return hashes
