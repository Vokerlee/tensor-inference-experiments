"""Verify all versions and replay against the existing, unduplicated profiles."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main() -> None:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=directory.parents[2])
    args = parser.parse_args()
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / manifest["archive"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["archive_sha256"]
    for path, digest in manifest["input_sha256"].items():
        assert hashlib.sha256((args.repository / path).read_bytes()).hexdigest() == digest
    results = {}
    with zipfile.ZipFile(directory / manifest["archive"]) as bundle, tempfile.TemporaryDirectory() as work:
        assert set(bundle.namelist()) == set(manifest["members"])
        for name, digest in manifest["members"].items():
            assert hashlib.sha256(bundle.read(name)).hexdigest() == digest
        auditor = Path(work) / "audit.py"
        auditor.write_bytes(bundle.read("checks/audit_weight_reuse_opportunity.py"))
        for label in ("initial", "first-spill", "final"):
            report_raw = bundle.read("data/" + label + ".json")
            report = json.loads(report_raw)
            for name, digest in report["source_sha256"].items():
                assert hashlib.sha256(bundle.read(manifest["sources"][label][name])).hexdigest() == digest
            data = Path(work) / (label + ".json")
            data.write_bytes(report_raw)
            checked = subprocess.run([sys.executable, str(auditor), str(data),
                                      "--repository", str(args.repository.resolve())],
                                     capture_output=True, text=True, check=True)
            results[label] = json.loads(checked.stdout)
    print(json.dumps({"status": "complete", "versions": results,
                      "archive_sha256": manifest["archive_sha256"],
                      "members": len(manifest["members"])}))


if __name__ == "__main__":
    main()
