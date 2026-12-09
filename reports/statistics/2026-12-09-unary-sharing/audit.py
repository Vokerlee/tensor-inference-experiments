"""Check every capsule member, then independently replay its exact laws."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main() -> None:
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "manifest.json").read_text())
    archive_path = directory / manifest["archive"]
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == manifest["archive_sha256"]
    with zipfile.ZipFile(archive_path) as bundle, tempfile.TemporaryDirectory() as temporary:
        assert set(bundle.namelist()) == set(manifest["members"])
        for name, digest in manifest["members"].items():
            raw = bundle.read(name)
            assert hashlib.sha256(raw).hexdigest() == digest
        report = json.loads(bundle.read("data/report.json"))
        for name, digest in report["source_sha256"].items():
            assert hashlib.sha256(bundle.read("sources/" + name)).hexdigest() == digest
        # Extract only the two known files needed for replay.
        target = Path(temporary)
        auditor = target / "audit_unary_sharing.py"
        data = target / "report.json"
        auditor.write_bytes(bundle.read("checks/audit_unary_sharing.py"))
        data.write_bytes(bundle.read("data/report.json"))
        result = subprocess.run([sys.executable, str(auditor), str(data)],
                                check=True, capture_output=True, text=True)
        answer = json.loads(result.stdout)
    print(json.dumps({**answer, "archive_sha256": manifest["archive_sha256"],
                      "archive_members": len(manifest["members"])}))


if __name__ == "__main__":
    main()
