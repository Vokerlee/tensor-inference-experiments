"""Large-file fingerprint equality and best-effort per-chunk cache release."""

import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest


def test_chunked_digest_and_cache_ranges(tmp_path, monkeypatch):
    data = b"01234567" * (1024**2 + 1)
    path = tmp_path / "weights"
    path.write_bytes(data)
    calls = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, offset, size, mode: calls.append((offset, size)))
    assert digest(path, release_cache=True) == hashlib.sha256(data).hexdigest() == digest(path)
    assert calls[0][0] == 0 and sum(size for _, size in calls) == len(data)
    assert all(offset + size == following for (offset, size), (following, _) in zip(calls, calls[1:]))


def test_unavailable_advice_does_not_change_fingerprint(tmp_path, monkeypatch):
    path = tmp_path / "weights"
    path.write_bytes(b"bounded digest")

    def unsupported(*args):
        raise OSError("advice unavailable")

    monkeypatch.setattr(os, "posix_fadvise", unsupported)
    assert digest(path, release_cache=True) == digest(path)
