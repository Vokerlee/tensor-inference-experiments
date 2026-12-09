"""Verify capsule integrity and independently replay all constructed rows."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile


def main():
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "manifest.json").read_text())
    archive = directory / manifest["archive"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["archive_sha256"]
    with TemporaryDirectory(prefix="pending-range-") as temporary:
        target = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            assert len(bundle.namelist()) == len(set(bundle.namelist()))
            assert set(bundle.namelist()) == set(manifest["members"])
            for name, digest in manifest["members"].items():
                raw = bundle.read(name)
                assert hashlib.sha256(raw).hexdigest() == digest
                relative = Path(name)
                assert not relative.is_absolute() and ".." not in relative.parts
                path = target / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
        subprocess.run([sys.executable, str(target / "checks/audit_pending_norm_range.py"),
                        str(target / "data/report.json"), "--output", str(target / "replay.json")],
                       check=True)
        assert json.loads((target / "replay.json").read_text()) == json.loads(
            (target / "data/audit.json").read_text()
        )


if __name__ == "__main__":
    main()
