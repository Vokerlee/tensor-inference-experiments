"""Protect full scientific records and immutable archive provenance."""

import gzip
import json

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from archive_statistics import archive, verify


def test_archive_retains_large_integers_histograms_and_dirty_status(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    source = root / "run.json"
    report = {
        "model": "example",
        "experiments": {"commit": "abc", "dirty": True},
        "counter": 2**63 + 37,
        "histogram": {"-17": 4},
        "errors": [0.0, 1e-34, None],
        "settings": {"output": "/home/person/experiment/results/run.json"},
    }
    source.write_text(json.dumps(report))
    destinations = [tmp_path / "first", tmp_path / "second"]
    for destination in destinations:
        manifest = archive(root, destination, [source])
        verify(destination)
        entry = manifest["files"][0]
        restored = json.loads(
            gzip.decompress((destination / entry["archive"]).read_bytes())
        )
        assert restored == {**report, "settings": {"output": "<local-path>/run.json"}}
        assert entry["normalized_fields"] == ["/settings/output"]
        assert entry["experiments"]["dirty"] is True
    assert (destinations[0] / "run.json.gz").read_bytes() == (
        destinations[1] / "run.json.gz"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        archive(root, destinations[0], [source])
    (destinations[0] / "run.json.gz").write_bytes(gzip.compress(b'{"counter": 0}'))
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify(destinations[0])


def test_unreviewed_path_rejected_before_creating_archive(tmp_path):
    source = tmp_path / "source.json"
    source.write_text('{"unreviewed": "/home/person/private"}')
    destination = tmp_path / "archive"
    with pytest.raises(ValueError, match="unreviewed"):
        archive(tmp_path, destination, [source])
    assert not destination.exists()


def test_declared_profile_path_normalization_preserves_numerical_values():
    from archive_statistics import portable_payload
    import json

    raw = json.dumps(
        {
            "profile": "/home/research/models/geometry.json",
            "macs": 123456,
            "profile_sha256": "fixed-profile-identity",
        }
    ).encode()
    payload, changed = portable_payload(raw)
    value = json.loads(payload)
    assert value["profile"] == "<local-path>/geometry.json"
    assert (
        value["macs"] == 123456 and value["profile_sha256"] == "fixed-profile-identity"
    )
    assert changed == ["/profile"]


def test_compressed_attachment_keeps_referenced_bytes_and_is_verified(tmp_path):
    source = tmp_path / "details.json.gz"
    original = gzip.compress(b'{"histogram": [0, 3, 5]}', mtime=123)
    source.write_bytes(original)
    destination = tmp_path / "archive"
    manifest = archive(tmp_path, destination, [source])
    assert (destination / "details.json.gz").read_bytes() == original
    entry = manifest["files"][0]
    assert entry["archive"] == "details.json.gz"
    assert entry["archive_sha256"] == entry["source_sha256"]
    verify(destination)


def test_plain_and_compressed_attachment_collision_rejected_before_writing(tmp_path):
    plain = tmp_path / "details.json"
    compressed = tmp_path / "details.json.gz"
    plain.write_bytes(b'{"counter": 3}')
    compressed.write_bytes(gzip.compress(plain.read_bytes()))
    destination = tmp_path / "archive"
    with pytest.raises(ValueError, match="same archive"):
        archive(tmp_path, destination, [plain, compressed])
    assert not destination.exists()


def test_compressed_jsonl_retains_every_record_and_original_container(tmp_path):
    source = tmp_path / "contexts.jsonl.gz"
    records = [{"counter": 2**63 + 11, "error": 1e-31}, {"histogram": [0, 3, 5]}]
    payload = "".join(json.dumps(record) + "\n" for record in records).encode()
    source.write_bytes(gzip.compress(payload, mtime=10))
    destination = tmp_path / "archive"
    manifest = archive(tmp_path, destination, [source])
    entry = manifest["files"][0]
    assert entry["source_format"] == "jsonl"
    assert (destination / entry["archive"]).read_bytes() == source.read_bytes()
    verify(destination)


def test_jsonl_normalizes_only_reviewed_paths_and_stays_one_record_per_line(tmp_path):
    source = tmp_path / "contexts.jsonl"
    source.write_text('{"profile": "/home/person/input.json", "counter": 7}\n')
    destination = tmp_path / "archive"
    entry = archive(tmp_path, destination, [source])["files"][0]
    payload = gzip.decompress((destination / entry["archive"]).read_bytes())
    assert len(payload.splitlines()) == 1
    assert json.loads(payload) == {"profile": "<local-path>/input.json", "counter": 7}
    assert entry["normalized_fields"] == ["/records/0/profile"]
    verify(destination)


def test_jsonl_archive_and_verify_never_decompress_whole_attachment(
    tmp_path, monkeypatch
):
    source = tmp_path / "many.jsonl.gz"
    with gzip.open(source, "wb") as stream:
        for _ in range(1000):
            stream.write(b'{"counter":9223372036854775845,"values":[0,1e-31]}\n')

    def forbidden(*args, **kwargs):
        raise AssertionError("whole-payload gzip decompression is forbidden")

    monkeypatch.setattr(gzip, "decompress", forbidden)
    destination = tmp_path / "archive"
    archive(tmp_path, destination, [source])
    verify(destination)
    assert (destination / source.name).read_bytes() == source.read_bytes()
