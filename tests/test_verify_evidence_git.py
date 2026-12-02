"""Immutable Git verification catches ignored files and committed corruption."""

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_evidence_git import verify


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


def repository(root):
    git(root, "init", "-q")
    git(root, "config", "user.name", "Evidence Test")
    git(root, "config", "user.email", "evidence@example.invalid")
    folder = root / "reports/statistics/test"
    folder.mkdir(parents=True)
    return folder


def commit(root):
    git(root, "add", ".")
    git(root, "commit", "-qm", "test evidence")


def record(name, data):
    return {
        "source": name,
        "archive": name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def test_ignored_log_on_disk_is_not_published_evidence(tmp_path):
    folder = repository(tmp_path)
    (tmp_path / ".gitignore").write_text("*.log\n")
    data = b"complete scientific log\n"
    (folder / "run.log").write_bytes(data)
    (folder / "evidence.json").write_text(
        json.dumps({"files": [record("run.log", data)]})
    )
    commit(tmp_path)
    with pytest.raises(ValueError, match="missing from Git"):
        verify(tmp_path)
    git(tmp_path, "add", "-f", "reports/statistics/test/run.log")
    git(tmp_path, "commit", "-qm", "preserve owned log")
    assert verify(tmp_path)["git_blob_hashes_checked"] == 1
    (folder / "run.log").write_bytes(b"changed working tree")
    assert verify(tmp_path)["git_blob_hashes_checked"] == 1
    git(tmp_path, "add", "-f", "reports/statistics/test/run.log")
    git(tmp_path, "commit", "-qm", "corrupt committed log")
    with pytest.raises(ValueError, match="differs from manifest"):
        verify(tmp_path)


def test_payload_hash_and_aliases_are_checked_independently(tmp_path):
    folder = repository(tmp_path)
    raw = b'{"status":"complete"}\n'
    data = gzip.compress(raw, mtime=0)
    (folder / "report.json.gz").write_bytes(data)
    entry = {
        "source": "report.json",
        "archive": "report.json.gz",
        "archive_bytes": len(data),
        "archive_sha256": hashlib.sha256(data).hexdigest(),
        "payload_bytes": len(raw),
        "payload_sha256": "0" * 64,
    }
    index = folder / "index.json"
    index.write_text(json.dumps({"files": [entry, entry]}))
    commit(tmp_path)
    with pytest.raises(ValueError, match="payload differs"):
        verify(tmp_path)
    entry["payload_sha256"] = hashlib.sha256(raw).hexdigest()
    index.write_text(json.dumps({"files": [entry, entry]}))
    commit(tmp_path)
    result = verify(tmp_path)
    assert result["attachment_references"] == 2
    assert (
        result["unique_attachments"]
        == result["git_blob_hashes_checked"]
        == result["gzip_payloads_checked"]
        == 1
    )


def test_manifest_directory_escape_is_rejected(tmp_path):
    folder = repository(tmp_path)
    (folder / "evidence.json").write_text(
        json.dumps({"files": [record("../outside.log", b"x")]})
    )
    commit(tmp_path)
    with pytest.raises(ValueError, match="escapes"):
        verify(tmp_path)
