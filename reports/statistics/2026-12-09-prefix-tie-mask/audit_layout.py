"""Verify paid-layout evidence while reusing the original unchanged inputs."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=directory.parents[2])
    parser.add_argument("--prior-capsule", type=Path, default=directory / "evidence.zip")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repository / "scripts"))
    import audit_prefix_layout as independent

    manifest = json.loads((directory / "layout-manifest.json").read_text())
    for filename, digest in manifest["auditor_sha256"].items():
        assert sha((args.repository / "scripts" / filename).read_bytes()) == digest
    raw = (directory / manifest["archive"]).read_bytes()
    prior = args.prior_capsule.read_bytes()
    assert sha(raw) == manifest["archive_sha256"] and sha(prior) == manifest["prior_archive_sha256"]
    with zipfile.ZipFile(io.BytesIO(raw)) as archive, zipfile.ZipFile(io.BytesIO(prior)) as previous:
        assert set(archive.namelist()) == set(manifest["members"])
        for name, digest in manifest["members"].items():
            assert sha(archive.read(name)) == digest
        report = json.loads(archive.read("gpu/report.json"))
        assert report["status"] == "complete" and not report["experiments"]["dirty"]
        for filename, digest in report["source_sha256"].items():
            assert sha(archive.read(manifest["sources"][filename])) == digest
        assert sha(previous.read(manifest["original_input_member"])) == report["original_input_sha256"]
        names = ("frozen_pv", "constructed_ties")
        result = independent.audit(report,
            np.load(io.BytesIO(previous.read(manifest["inputs_member"]))),
            {name: archive.read("gpu/" + name + "-outputs.bin") for name in names},
            {name: archive.read("gpu/" + name + "-stdout.txt").decode() for name in names})
        assert result == json.loads(archive.read("checks/independent-audit.json"))
    print(json.dumps({**result, "archive_sha256": manifest["archive_sha256"],
                      "members": len(manifest["members"])}))


if __name__ == "__main__":
    main()
