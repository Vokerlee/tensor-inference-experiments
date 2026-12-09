"""Replay the complete capsule without importing its mathematical producers."""

from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zipfile

import numpy as np

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_carry_domain_precision as independent


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def trunc_binary32(value):
    candidate = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    bits = struct.unpack("<I", struct.pack("<f", candidate))[0]
    if Fraction(candidate) > value:
        candidate = struct.unpack("<f", struct.pack("<I", bits - 1))[0]
    return candidate


def check_native(report, outputs):
    checked = 0
    assert outputs.shape == (len(report["records"]), 128)
    for row, output in zip(report["records"], outputs, strict=True):
        left, right = np.zeros((16, 16)), np.zeros((16, 8))
        weight = struct.unpack("<ee", struct.pack("<I", row["packed_weight"]))
        addends = [struct.unpack("<f", struct.pack("<I", row[key]))[0]
                   for key in ("accumulator_bits", "partner_accumulator_bits")]
        assert [Fraction(value) for value in addends] == [Fraction(row["c"]), Fraction(row["partner_c"])]
        for lane in range(32):
            group, within = divmod(lane, 4)
            pair = struct.unpack("<ee", struct.pack("<I", row["packed_last"] if within == 3 else row["packed_full"]))
            for entry in range(2):
                left[group, 2 * within + entry] = pair[entry]
                left[group + 8, 2 * within + entry] = pair[entry]
                right[2 * within + entry, group] = weight[entry]
        for lane in range(32):
            group, within = divmod(lane, 4)
            for index in range(4):
                y, x = group + (8 if index >= 2 else 0), 2 * within + index % 2
                subtotal = sum(Fraction(left[y, k]) * Fraction(right[k, x]) for k in range(16))
                assert subtotal == Fraction(row["subtotal"])
                expected = trunc_binary32(subtotal + Fraction(addends[index % 2]))
                assert output[4 * lane + index].view(np.uint32) == np.float32(expected).view(np.uint32)
                checked += 1
    return checked


def main():
    manifest = json.loads((DIRECTORY / "manifest.json").read_text())
    assert sha(Path(independent.__file__).read_bytes()) == manifest["audit_module_sha256"]
    archive = (DIRECTORY / manifest["archive"]).read_bytes()
    assert sha(archive) == manifest["archive_sha256"]
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        assert set(bundle.namelist()) == set(manifest["members"])
        for name, digest in manifest["members"].items():
            assert sha(bundle.read(name)) == digest
        reports = {}
        for name, dataset in manifest["datasets"].items():
            report = json.loads(bundle.read(dataset["report"]))
            assert report["status"] == "complete" and not report["experiments"]["dirty"]
            for filename, digest in report["source_sha256"].items():
                assert sha(bundle.read(dataset["sources"][filename])) == digest
            reports[name] = report
        domains = reports["domains"]["records"]
        rows = {(row["fraction_bits"], row["k"]): row for row in domains}
        assert set(rows) == {(f, 1 << m) for f in range(1, 11) for m in range(1, 13)}
        coverage = independent.verify_domain_bounds(rows)
        pairs, alternatives = independent.verify_separators(domains)
        for name in ("carry-domain-independent-audit-20261209.json.gz",
                     "carry-domain-public-audit-20261209.json.gz"):
            recorded = json.loads(gzip.decompress(bundle.read("checks/" + name)))
            assert recorded["small_domains"] == coverage
            assert recorded["producer_report_sha256"] == sha(bundle.read(manifest["datasets"]["domains"]["report"]))
            assert recorded["separating_pairs"] == pairs
            assert recorded["rejected_precision_mode_pairs"] == alternatives
        words = 0
        for name in ("packed", "default"):
            dataset = manifest["datasets"][name]
            outputs = np.load(io.BytesIO(bundle.read(dataset["outputs.npz"])))["outputs"]
            words += check_native(reports[name], outputs)
            assert reports[name]["mma_instructions"] == len(reports[name]["records"])
            if name == "packed":
                assert reports[name]["packed_pair"] and reports[name]["mma_instructions"] == 1
                assert np.unique(outputs).size == 2
                assert not reports[name]["records"][0]["matches_early"]
        for name in bundle.namelist():
            if name.startswith("resources/") and name.endswith("-state.json"):
                state = json.loads(bundle.read(name))
                assert state["status"] == "complete" and state["exit_code"] == 0
                assert state["host_minimum"] >= 4 * 1024**3
    print(json.dumps({"status": "complete", "members": len(manifest["members"]),
                      "domains": len(rows), "enumerated_small_domains": len(coverage),
                      "paired_separators": pairs, "rejected_precision_mode_pairs": alternatives,
                      "native_words": words, "packed_mma_instructions": 1,
                      "archive_sha256": manifest["archive_sha256"]}))


if __name__ == "__main__":
    main()
