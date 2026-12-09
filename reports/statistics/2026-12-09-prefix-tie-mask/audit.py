"""Replay every archived prefix, native word, mask and timing without producers."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=directory.parents[2])
    args = parser.parse_args()
    sys.path.insert(0, str(args.repository / "scripts"))
    import audit_prefix_tie as independent

    manifest = json.loads((directory / "manifest.json").read_text())
    assert sha(Path(independent.__file__).read_bytes()) == manifest["audit_module_sha256"]
    raw = (directory / manifest["archive"]).read_bytes()
    assert sha(raw) == manifest["archive_sha256"]
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        for name, digest in manifest["members"].items():
            assert sha(archive.read(name)) == digest
        reports = {}
        for name, dataset in manifest["datasets"].items():
            payload = archive.read(dataset["report"])
            report = json.loads(gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload)
            assert report["status"] == "complete" and not report["experiments"]["dirty"]
            for filename, digest in report["source_sha256"].items():
                assert sha(archive.read(dataset["sources"][filename])) == digest
            reports[name] = report
        math = independent.audit_math(reports["math"])
        names = ("frozen_pv", "constructed_ties")
        native = {name: archive.read("gpu/" + name + "-outputs.bin") for name in names}
        stdout = {name: archive.read("gpu/" + name + "-stdout.txt").decode() for name in names}
        gpu = independent.audit_gpu(reports["gpu"], archive.read("gpu/inputs.npz"), native, stdout)
        original = archive.read("gpu/original-input.txt")
        assert sha(original) == reports["gpu"]["original_input_sha256"]
        recorded = json.loads(gzip.decompress(archive.read("checks/independent-audit.json.gz")))
        assert recorded == {"status": "complete", "math": math, "gpu": gpu}
        for name in archive.namelist():
            if name.startswith("resources/") and name.endswith("-state.json"):
                state = json.loads(archive.read(name))
                assert state["status"] == "complete" and state["exit_code"] == 0
                assert state["host_minimum"] >= 4 * 1024**3
        ratios = [row["ratio_to_best_exact_control"] for row in reports["gpu"]["records"]
                  if row["method"] == "prefix_tie_mask"]
    print(json.dumps({"status": "complete", "members": len(manifest["members"]),
                      "math": math, "native_output_words": gpu["output_words"],
                      "admission_words": gpu["admission_words"],
                      "prefix_ratios": ratios, "candidate_faster_cases": sum(ratio < 1 for ratio in ratios),
                      "archive_sha256": manifest["archive_sha256"]}))


if __name__ == "__main__":
    main()
